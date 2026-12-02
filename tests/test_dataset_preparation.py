"""Offline checks for archive safety, restart behavior, and metadata completeness."""
import hashlib
import importlib.util
import io
import http.server
import json
from pathlib import Path
import stat
import socket
import subprocess
import threading
import struct
import zlib
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_datasets", ROOT / "scripts/prepare_datasets.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def extract(self, archive):
        prepare.extract_archive(archive, self.root / "data", self.root / "receipt.json", prepare.digest(archive))

    def test_archive_roundtrip_and_missing_file_repair(self):
        for suffix in ("zip", "tgz"):
            with self.subTest(suffix=suffix):
                archive = self.root / ("example." + suffix)
                if suffix == "zip":
                    with zipfile.ZipFile(archive, "w") as stream:
                        stream.writestr("scene/frame.png", b"payload")
                else:
                    with tarfile.open(archive, "w:gz") as stream:
                        member = tarfile.TarInfo("scene/frame.png")
                        member.size = 7
                        stream.addfile(member, io.BytesIO(b"payload"))
                self.extract(archive)
                destination = self.root / "data/scene/frame.png"
                self.assertEqual(destination.read_bytes(), b"payload")
                self.extract(archive)
                destination.unlink()
                self.extract(archive)
                self.assertEqual(destination.read_bytes(), b"payload")

    def test_zip_traversal_preflight_writes_no_members(self):
        for name in ("../escape", "/absolute", "nested/../../escape", "C:/escape", "nested\\escape"):
            with self.subTest(name=name):
                archive = self.root / "bad.zip"
                with zipfile.ZipFile(archive, "w") as stream:
                    stream.writestr("otherwise-safe", b"safe")
                    stream.writestr(name, b"bad")
                with self.assertRaises(ValueError):
                    self.extract(archive)
                self.assertFalse((self.root / "data/otherwise-safe").exists())
                self.assertFalse((self.root / "escape").exists())

    def test_tar_links_devices_and_traversal_rejected(self):
        for kind, name in ((tarfile.SYMTYPE, "link"), (tarfile.LNKTYPE, "link"),
                           (tarfile.FIFOTYPE, "fifo"), (tarfile.REGTYPE, "../escape")):
            with self.subTest(kind=kind, name=name):
                archive = self.root / "bad.tgz"
                with tarfile.open(archive, "w:gz") as stream:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    member.linkname = "../escape"
                    stream.addfile(member)
                with self.assertRaises(ValueError):
                    self.extract(archive)

    def test_zip_symlink_and_existing_destination_symlink_rejected(self):
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            member = zipfile.ZipInfo("link")
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
            stream.writestr(member, "../escape")
        with self.assertRaises(ValueError):
            self.extract(archive)
        (self.root / "data").mkdir(exist_ok=True)
        (self.root / "outside").mkdir()
        (self.root / "data/scene").symlink_to(self.root / "outside", target_is_directory=True)
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("scene/frame.png", b"bad")
        with self.assertRaises(ValueError):
            self.extract(archive)
        self.assertFalse((self.root / "outside/frame.png").exists())

    def test_archive_resume_and_pinned_digest(self):
        source = self.root / "source.zip"
        with zipfile.ZipFile(source, "w") as stream:
            stream.writestr("file", b"payload")
        payload = source.read_bytes()
        downloads = self.root / "downloads"
        downloads.mkdir()
        partial = downloads / "example.zip.part"
        partial.write_bytes(payload[:20])
        entry = dict(filename="example.zip", url="https://example.invalid/data.zip",
                     bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        def complete(command, check):
            self.assertIn("--continue-at", command)
            self.assertEqual(partial.read_bytes(), payload[:20])
            with partial.open("ab") as stream:
                stream.write(payload[20:])
        with patch.object(prepare.subprocess, "run", side_effect=complete) as run:
            target, actual = prepare.download_archive(entry, downloads)
            self.assertEqual(actual, entry["sha256"])
            self.assertEqual(target.read_bytes(), payload)
            prepare.download_archive(entry, downloads)
            self.assertEqual(run.call_count, 1)
        target.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            prepare.download_archive(entry, downloads)

    def test_interrupted_http_transfer_resumes_from_new_partial_size(self):
        source = io.BytesIO()
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("frame", bytes(range(256)) * 1000)
        payload = source.getvalue()
        offsets, versions = [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                start = int(self.headers["Range"].split("=")[1].split("-")[0])
                offsets.append(start)
                versions.append(self.request_version)
                self.send_response(206)
                self.send_header("Content-Length", str(len(payload) - start))
                self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                self.end_headers()
                if len(offsets) == 1:
                    self.wfile.write(payload[start:start + 8192])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                else:
                    self.wfile.write(payload[start:])

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        downloads = self.root / "downloads"
        downloads.mkdir()
        (downloads / "example.zip.part").write_bytes(payload[:123])
        entry = dict(filename="example.zip", url=f"http://127.0.0.1:{server.server_port}/data.zip",
                     bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        with patch.object(prepare.time, "sleep"):
            target, actual = prepare.download_archive(entry, downloads)
        self.assertEqual(offsets, [123, 123 + 8192])
        self.assertEqual(versions, ["HTTP/1.1", "HTTP/1.1"])
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(actual, entry["sha256"])

    def test_exhausted_retries_keep_partial_without_publishing(self):
        downloads = self.root / "downloads"
        downloads.mkdir()
        partial = downloads / "example.zip.part"
        partial.write_bytes(b"prefix")
        entry = dict(filename="example.zip", url="https://example.invalid/data.zip",
                     bytes=1000, sha256="0" * 64)
        error = subprocess.CalledProcessError(18, "curl")
        with patch.object(prepare.subprocess, "run", side_effect=error) as run, \
                patch.object(prepare.time, "sleep"):
            with self.assertRaises(subprocess.CalledProcessError):
                prepare.download_archive(entry, downloads)
        self.assertEqual(run.call_count, 6)
        self.assertEqual(partial.read_bytes(), b"prefix")
        self.assertFalse((downloads / "example.zip").exists())
        self.assertFalse((downloads / "example.zip.download.json").exists())

    def test_public_folder_parser_keeps_more_than_fifty_entries(self):
        parser = prepare.DriveIndexParser()
        parser.feed(''.join(f'<a href="https://drive.google.com/file/d/id{i}/view"><span>frame{i}.png</span></a>' for i in range(120)))
        self.assertEqual(len(parser.rows), 120)
        self.assertEqual(parser.rows[-1]["name"], "frame119.png")

    def test_dycheck_error_page_never_published_and_corrupt_cache_repaired(self):
        data, cache = self.root / "data", self.root / "cache"
        relative = "scene/camera/0.json"
        target = data / "dycheck" / relative
        with patch.object(prepare, "fetch_bytes", return_value=b"<html>quota</html>"), patch.object(prepare.time, "sleep"):
            with self.assertRaises(ValueError):
                prepare.download_drive_file("id", relative, data, cache)
        self.assertFalse(target.exists())
        with patch.object(prepare, "fetch_bytes", return_value=b'{"orientation": [1]}') as fetch:
            prepare.download_drive_file("id", relative, data, cache)
            target.write_text("bad cache")
            prepare.download_drive_file("id", relative, data, cache)
            self.assertEqual(fetch.call_count, 2)
        self.assertEqual(json.loads(target.read_text()), {"orientation": [1]})

    def test_drive_confirmation_is_same_file_and_still_validates_payload(self):
        page = (b'<form action="https://drive.usercontent.google.com/download" method="get">'
                b'<input type="hidden" name="id" value="file_id">'
                b'<input type="hidden" name="export" value="download">'
                b'<input type="hidden" name="confirm" value="t">'
                b'<input type="hidden" name="uuid" value="1234-abcd"></form>')
        valid = b'{"orientation": [1]}'
        with patch.object(prepare, "fetch_bytes", side_effect=[page, valid]) as fetch:
            prepare.download_drive_file("file_id", "scene/camera/0.json", self.root / "data", self.root / "cache")
        self.assertEqual(fetch.call_count, 2)
        confirmed = prepare.urllib.parse.urlsplit(fetch.call_args.args[0])
        self.assertEqual(confirmed.netloc, "drive.usercontent.google.com")
        self.assertEqual(prepare.urllib.parse.parse_qs(confirmed.query),
                         {"id": ["file_id"], "export": ["download"], "confirm": ["t"], "uuid": ["1234-abcd"]})
        self.assertEqual((self.root / "data/dycheck/scene/camera/0.json").read_bytes(), valid)
        for bad in [page.replace(b"drive.usercontent.google.com", b"unrelated.example"),
                    page.replace(b'value="file_id"', b'value="another_file"'),
                    page.replace(b'method="get"', b'method="post"')]:
            with self.subTest(page=bad), patch.object(prepare, "fetch_bytes", return_value=bad) as fetch:
                self.assertEqual(prepare.fetch_drive_payload("file_id"), bad)
                self.assertEqual(fetch.call_count, 1)

    def test_transient_drive_error_page_is_retried_before_publication(self):
        good = b'{"orientation": [1]}'
        with patch.object(prepare, "fetch_bytes", side_effect=[b"<html>temporary error</html>", good]) as fetch, \
                patch.object(prepare.time, "sleep"):
            prepare.download_drive_file("id", "scene/camera/0.json", self.root / "data", self.root / "cache")
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual((self.root / "data/dycheck/scene/camera/0.json").read_bytes(), good)
        self.assertFalse((self.root / "data/dycheck/scene/camera/0.part.json").exists())

    def test_nrbgd_full_pose_file_cannot_accompany_reduced_images(self):
        folder = self.root / "nrgbd/scene"
        (folder / "images").mkdir(parents=True)
        (folder / "depth").mkdir()
        (folder / "images/img0.png").write_bytes(b"image")
        (folder / "depth/depth0.png").write_bytes(b"depth")
        (folder / "poses.txt").write_text("1 0 0 0\n" * 8)
        protocol = {"scenes": {"nrgbd": ["scene"]}, "input_frames": {"nrgbd": {"scene": ["img0.png"]}}}
        with self.assertRaisesRegex(ValueError, "complete, matching"):
            prepare.check_dataset("nrgbd", self.root, protocol)
        (folder / "poses.txt").write_text("1 0 0 0\n" * 4)
        prepare.check_dataset("nrgbd", self.root, protocol)

    def test_dycheck_checks_all_metadata_before_selected_frames(self):
        folder = self.root / "dycheck/scene"
        folder.mkdir(parents=True)
        (folder / "dataset.json").write_text('{"ids": ["0", "1"]}')
        (folder / "metadata.json").write_text('{"0": {"camera_id": 0}}')
        (folder / "extra.json").write_text('{"factor": 2}')
        protocol = {"scenes": {"dycheck": ["scene"]}, "input_frames": {"dycheck": {"scene": ["0"]}}}
        with self.assertRaises(KeyError):
            prepare.check_dataset("dycheck", self.root, protocol)

    def test_truncated_png_and_numpy_payloads_rejected(self):
        png = self.root / "frame.png"
        def chunk(name, payload):
            return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))
        payload = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        payload += chunk(b"IDAT", zlib.compress(b"\0\0\0\0")) + chunk(b"IEND", b"")
        png.write_bytes(payload)
        prepare.validate_drive_file(png)
        png.write_bytes(payload[:-2])
        with self.assertRaises(ValueError):
            prepare.validate_drive_file(png)
        npy = self.root / "depth.npy"
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 1)}\n"
        payload = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<f", 1.0)
        npy.write_bytes(payload)
        prepare.validate_drive_file(npy)
        npy.write_bytes(payload[:-1])
        with self.assertRaises(ValueError):
            prepare.validate_drive_file(npy)

    def test_eth3d_support_requires_exact_coverage_and_intact_masks(self):
        support = self.root / "support"
        support.mkdir()
        mask = support / "mask.png"
        mask.write_bytes(b"generated-mask")
        row = dict(scene="scene", image="dslr_images/image.JPG", mask="mask.png", mask_sha256=prepare.digest(mask))
        manifest = dict(protocol="eth3d-full-gt-support-v2", frames=[row])
        prepare.write_json(support / "manifest.json", manifest)
        protocol = {"input_frames": {"eth3d": {"scene": ["dslr_images/image.JPG"]}}}
        prepare.check_eth3d_support(support, protocol)
        mask.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare.check_eth3d_support(support, protocol)
        manifest["frames"].append(row)
        prepare.write_json(support / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            prepare.check_eth3d_support(support, protocol)

    def test_dry_run_has_pinned_sources_and_writes_nothing(self):
        data = self.root / "not-created"
        with patch("builtins.print") as output:
            prepare.main(["--data-root", str(data), "--dry-run"])
        plan = json.loads(output.call_args.args[0])
        self.assertEqual(len(plan["archives"]), 17)
        self.assertTrue(all(entry["sha256"] and entry["bytes"] for entry in plan["archives"]))
        self.assertFalse(data.exists())
        self.assertFalse((self.root / "dataset-downloads").exists())


if __name__ == "__main__":
    unittest.main()
