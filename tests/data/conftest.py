import pickle
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import socket
from socketserver import BaseServer
from threading import Thread
from typing import override

import pytest
import torch
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import calculate_md5


@dataclass
class CifarArchive:
    source: Path
    archive: Path
    root: Path
    requests: list[str]


@pytest.fixture
def cifar_archive(
    tmp_path: Path, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> Iterator[CifarArchive]:
    source = tmp_path / "source"
    folder = source / CIFAR100.base_folder
    folder.mkdir(parents=True)
    for filename, count, value, labels in [
        ("train", 4, 17, [0, 1, 2, 3]),
        ("test", 2, 29, [4, 5]),
    ]:
        pixels = torch.full(
            size=(count, 3072),
            fill_value=value,
            dtype=torch.uint8,
            device=device,
        )
        with (folder / filename).open(mode="wb") as stream:
            pickle.dump(
                obj={"data": pixels.cpu().numpy(), "fine_labels": labels},
                file=stream,
            )
    with (folder / "meta").open(mode="wb") as stream:
        pickle.dump(
            obj={"fine_label_names": [f"class-{i}" for i in range(100)]},
            file=stream,
        )
    archive = source / CIFAR100.filename
    with tarfile.open(name=archive, mode="w:gz") as bundle:
        bundle.add(name=folder, arcname=CIFAR100.base_folder)
    requests: list[str] = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(
            self,
            request: socket,
            client_address: tuple[str, int],
            server: BaseServer,
        ) -> None:
            super().__init__(
                request=request,
                client_address=client_address,
                server=server,
                directory=str(source),
            )

        @override
        def do_GET(self) -> None:
            requests.append(self.path)
            super().do_GET()

    server = ThreadingHTTPServer(
        server_address=("127.0.0.1", 0), RequestHandlerClass=Handler
    )
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        monkeypatch.setattr(
            target=CIFAR100,
            name="url",
            value=f"http://127.0.0.1:{server.server_port}/{archive.name}",
        )
        for name, filename in [("train_list", "train"), ("test_list", "test")]:
            monkeypatch.setattr(
                target=CIFAR100,
                name=name,
                value=[[filename, calculate_md5(fpath=folder / filename)]],
            )
        monkeypatch.setattr(
            target=CIFAR100,
            name="meta",
            value={
                "filename": "meta",
                "key": "fine_label_names",
                "md5": calculate_md5(fpath=folder / "meta"),
            },
        )
        monkeypatch.setattr(
            target=CIFAR100,
            name="tgz_md5",
            value=calculate_md5(fpath=archive),
        )
        yield CifarArchive(
            source=source,
            archive=archive,
            root=tmp_path / "download root",
            requests=requests,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
