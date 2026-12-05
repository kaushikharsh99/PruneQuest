"""Verify an installed PruneQuest wheel serves the freshly built Studio frontend."""

import argparse
from html.parser import HTMLParser
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit


class AssetReferences(HTMLParser):
    """Collect paths that the generated HTML asks the browser to load."""

    def __init__(self):
        super().__init__()
        self.paths: set[str] = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and (key == "src" or (tag == "link" and key == "href")):
                url = urlsplit(value)
                if not url.scheme and not url.netloc and url.path:
                    self.paths.add(unquote(url.path).lstrip("/"))


def verify(expected_static: Path):
    from fastapi.testclient import TestClient
    from prunequest.studio import server

    installed = distribution("prunequest")
    wheel_files = {file.as_posix() for file in installed.files or ()}
    server_path = "prunequest/studio/server.py"
    if (
        server_path not in wheel_files
        or Path(server.__file__).resolve() != Path(installed.locate_file(server_path)).resolve()
    ):
        raise RuntimeError(f"Studio must be imported from the installed wheel, got {server.__file__}")

    index_path = expected_static / "index.html"
    references = AssetReferences()
    references.feed(index_path.read_text(encoding="utf-8"))
    if not references.paths:
        raise RuntimeError("Generated Studio HTML has no local asset references.")

    files = {
        file.relative_to(expected_static).as_posix(): file
        for file in expected_static.rglob("*")
        if file.is_file()
    }
    missing = references.paths - files.keys()
    if missing:
        raise RuntimeError(f"Generated HTML references missing files: {', '.join(sorted(missing))}")

    with TestClient(server.create_app()) as client:
        for path, file in sorted(files.items()):
            if f"prunequest/studio/static/{path}" not in wheel_files:
                raise RuntimeError(f"Studio file missing from the installed wheel: {path}")
            request_path = "/" if path == "index.html" else "/" + quote(path)
            response = client.get(request_path)
            response.raise_for_status()
            if response.content != file.read_bytes():
                raise RuntimeError(f"Wheel serves different bytes than the Studio build at {request_path}")

    print(f"Verified Studio HTML and {len(files) - 1} generated files from the installed wheel.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-static", type=Path, required=True, help="Fresh Studio build output")
    args = parser.parse_args()
    verify(args.expected_static)


if __name__ == "__main__":
    main()
