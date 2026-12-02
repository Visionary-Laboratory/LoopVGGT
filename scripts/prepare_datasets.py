#!/usr/bin/env python3
"""Download public benchmark inputs, safely extract them, and check required files.

Requires Python >= 3.10 and curl. No model code, GPU, account, or Python package
is needed. See docs/datasets.md for sources, licenses, and download scope.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
DA3_REVISION = "cb98821d5d4f721704f11bafde0403826b82b638"
DYCHECK_FOLDER = "1cBw3CUKu2sWQfc_1LbFZGbpdQyTFzDEX"
# DA3 hashes are upstream Git LFS SHA-256 identifiers at DA3_REVISION.
DA3_ARCHIVES = {'7scenes': [3553806786, '4fc12afe9922c975068abd8918b897580926a932b718ad7646f6822205ef5b88'],
 'dtu': [8870335043, '1cf441e062db6d76c153db2b62f37de238127fbb1f57fc32bb5d2a525979e382'],
 'dtu64': [1778869436, 'be1dc7c4a8f88981d64dcd142c8821a48d10e068dfc52264f7cf6ab5c9c2f70f'],
 'eth3d': [15101568883, '2a12b961e72566e194d707db02f2be65686ff12ad5f4347cb16b4c266b2d6917'],
 'hiroom': [716098077, 'c2e3afbdb86a6dbbf9434c214f4e910d8c13f3a11c7e14b414d08bafa1be52d5'],
 'scannetpp': [10830641822, '01f8ce1996ac64ba1dc9770c4f52db139f91c5c1a0d8a98107ef38fe45490d6c']}
# TUM hashes were measured from the official public archives on 2026-11-20.
TUM_ARCHIVES = {'rgbd_dataset_freiburg3_sitting_halfsphere': [651422497,
                                               'ba9f0fab0d07e22f04fbfae16eb4e3fb44088a32c920ad36c782b5024ed4b767'],
 'rgbd_dataset_freiburg3_sitting_rpy': [485314017,
                                        '2ac397fff9e21cbfad707d549bc07b83d27fe02f59f3678072e9a7bba684a67e'],
 'rgbd_dataset_freiburg3_sitting_static': [443506009,
                                           '6239d4b7f6edcab719b51c76434acdc238d03dad666758b51e6046992a7c3914'],
 'rgbd_dataset_freiburg3_sitting_xyz': [775406859,
                                        '05c071672cda22a668860a935124737a4eb4fa772cbad372e73d5a99ce4be205'],
 'rgbd_dataset_freiburg3_walking_halfsphere': [639559931,
                                               'c4984f4894724398590dcf18c3d9d54dbb76cce925d51695f44ad8e697fc8458'],
 'rgbd_dataset_freiburg3_walking_rpy': [533565255,
                                        '8727e72a01da0150996aa98a63682e1798e4d6d196c30d35e8f693b33fba3d5d'],
 'rgbd_dataset_freiburg3_walking_static': [474074105,
                                           '8aca832bf01746aa95fcc0b15bf42d78ad3bb8edef672ba4cc94a404b194f6c1'],
 'rgbd_dataset_freiburg3_walking_xyz': [527550055,
                                        '1459e9488ac0e61a2ec80dfbc35cfb77942f6d8eabded1c8d26a70be650d0e1d']}
# Other non-versioned official archive hashes were measured on 2026-11-20.
OTHER_ARCHIVES = {
    "nrgbd": [("neural_rgbd_data.zip", "https://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip", 7785287298, "a0439582062c593989b8aff48bbc871cd493bfa2d81c175d93be77838b2541ec")],
    "sintel": [
        ("MPI-Sintel-training_images.zip", "https://files.is.tue.mpg.de/sintel/MPI-Sintel-training_images.zip", 1780524916, "5bc1ca905ccd56e12289e8dd8a6fef8e34f0623dba03262d604d65e1fe3cd375"),
        ("MPI-Sintel-depth-training-20150305.zip", "https://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip", 1601251750, "963831c841da8bc64665f76a67158c26ea335d622979e7e70ffa65a92d881e04"),
    ],
}
DATASETS = ("hiroom", "eth3d", "7scenes", "scannetpp", "dtu", "dtu64", "nrgbd", "dycheck", "sintel", "tum_dynamic")


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if path.is_symlink() or temporary.is_symlink():
        raise ValueError(f"Refusing JSON destination symlink: {path}")
    temporary.unlink(missing_ok=True)
    with temporary.open("x") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def safe_target(root, name):
    """Reject traversal, Windows paths, and symlinks already in the target tree."""
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe relative path: {name!r}")
    root = root.resolve()
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Path leaves destination: {name!r}")
    for part in [target, *target.parents]:
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Refusing destination symlink: {part}")
    return target


def verify(path, size=None, sha256=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Missing or wrong-sized download: {path}")
    actual = digest(path)
    if sha256 is not None and actual != sha256:
        raise ValueError(f"SHA-256 mismatch: {path}; remove the corrupt file and retry")
    return actual


def download_archive(entry, download_dir):
    target = safe_target(download_dir, entry["filename"])
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_name(target.name + ".download.json")
    expected_hash = entry["sha256"]
    expected_size = entry["bytes"]
    if receipt.is_file():
        previous = read_json(receipt)
        if previous["url"] != entry["url"]:
            raise ValueError(f"Source changed; use a fresh download directory: {target}")
        expected_hash = expected_hash or previous["sha256"]
        expected_size = expected_size or previous["bytes"]
    if target.exists():
        actual = verify(target, expected_size, expected_hash)
    else:
        partial = safe_target(download_dir, target.name + ".part")
        # A completed transfer may have been interrupted before publication.
        complete = False
        if partial.is_file() and expected_size is not None and partial.stat().st_size == expected_size:
            actual = verify(partial, expected_size, expected_hash)
            complete = True
        if not complete:
            print(f"Downloading {entry['filename']}", flush=True)
            # HTTP/2 proxy resets can discard minutes of archive progress. Use
            # HTTP/1.1 and a fresh curl process per retry so -C - re-reads the
            # current partial size, rather than curl's original retry offset.
            command = [
                "curl", "--http1.1", "--fail", "--location", "--retry", "0",
                "--connect-timeout", "30", "--speed-time", "120", "--speed-limit", "1024",
                "--continue-at", "-", "--output", str(partial), entry["url"],
            ]
            for attempt in range(6):
                try:
                    subprocess.run(command, check=True)
                    break
                except subprocess.CalledProcessError:
                    # A late transport error can arrive after all bytes; the
                    # size/hash verification below still decides acceptance.
                    if (expected_size is not None and partial.is_file()
                            and partial.stat().st_size == expected_size):
                        break
                    if attempt == 5:
                        raise
                    print(f"Retrying {entry['filename']} from its saved partial file", flush=True)
                    time.sleep(min(2 ** attempt, 30))
            actual = verify(partial, expected_size, expected_hash)
        # Inspect the container before publishing an HTML/error response as data.
        if entry["filename"].endswith(".zip"):
            with zipfile.ZipFile(partial) as archive:
                if not archive.infolist():
                    raise ValueError(f"Empty archive: {partial}")
        else:
            with tarfile.open(partial) as archive:
                if archive.next() is None:
                    raise ValueError(f"Empty archive: {partial}")
        partial.replace(target)
    write_json(receipt, dict(url=entry["url"], bytes=target.stat().st_size, sha256=actual))
    return target, actual


def extract_archive(archive_path, destination, receipt_path, archive_hash):
    """Preflight every member before writing; never restore links/devices/modes."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    is_zip = archive_path.name.endswith(".zip")
    opener = zipfile.ZipFile if is_zip else tarfile.open
    with opener(archive_path) as archive:
        members = archive.infolist() if is_zip else archive.getmembers()
        rows = []
        for member in members:
            name = member.filename if is_zip else member.name
            target = safe_target(destination, name)
            directory = member.is_dir() if is_zip else member.isdir()
            if is_zip:
                kind = stat.S_IFMT(member.external_attr >> 16)
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or (member.flag_bits & 1):
                    raise ValueError(f"Unsupported ZIP member: {name}")
                size = member.file_size
            else:
                if not (member.isdir() or member.isfile()):
                    raise ValueError(f"Unsupported TAR member: {name}")
                size = member.size
            rows.append((member, target, directory, size))
        # A receipt is only written after every archive member has been extracted.
        if receipt_path.is_file():
            previous = read_json(receipt_path)
            if (previous.get("archive_sha256") == archive_hash
                    and previous.get("destination") == str(destination)
                    and all(target.is_dir() if directory else target.is_file() and target.stat().st_size == size
                            for _, target, directory, size in rows)):
                print(f"Already extracted {archive_path.name}", flush=True)
                return
        print(f"Extracting {archive_path.name} ({len(rows)} entries)", flush=True)
        for member, target, directory, size in rows:
            if directory:
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Use exclusive creation so pre-existing temporary symlinks cannot be followed.
            temporary = target.with_name(target.name + ".loopvggt-part")
            if temporary.is_symlink():
                raise ValueError(f"Refusing temporary symlink: {temporary}")
            temporary.unlink(missing_ok=True)
            source = archive.open(member) if is_zip else archive.extractfile(member)
            with source, temporary.open("xb") as stream:
                shutil.copyfileobj(source, stream, 1024 * 1024)
            if temporary.stat().st_size != size:
                raise ValueError(f"Truncated archive member: {target}")
            temporary.replace(target)
    write_json(receipt_path, dict(archive_sha256=archive_hash, destination=str(destination), members=len(rows)))


def archive_plan(selected):
    entries = []
    for name in selected:
        if name in DA3_ARCHIVES:
            size, sha256 = DA3_ARCHIVES[name]
            url = f"https://huggingface.co/datasets/depth-anything/DA3-BENCH/resolve/{DA3_REVISION}/{name}.zip"
            entries.append(dict(dataset=name, filename=name + ".zip", url=url, bytes=size, sha256=sha256, extract_to="."))
        elif name == "tum_dynamic":
            for scene, (size, sha256) in TUM_ARCHIVES.items():
                filename = scene + ".tgz"
                entries.append(dict(dataset=name, filename=filename, url="https://cvg.cit.tum.de/rgbd/dataset/freiburg3/" + filename,
                                    bytes=size, sha256=sha256, extract_to=name))
        elif name in OTHER_ARCHIVES:
            for filename, url, size, sha256 in OTHER_ARCHIVES[name]:
                entries.append(dict(dataset=name, filename=filename, url=url, bytes=size, sha256=sha256, extract_to=name))
    return entries


class DriveIndexParser(HTMLParser):
    """The embedded public view lists all children, unlike the 50-item Drive page."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href", "")
        file_match = re.match(r"https://drive\.google\.com/file/d/([-\w]+)/view", href)
        folder_match = re.match(r"https://drive\.google\.com/drive/(?:u/\d+/)?folders/([-\w]+)", href)
        match = file_match or folder_match
        if match:
            self.current = dict(id=match.group(1), name="", folder=bool(folder_match))

    def handle_data(self, data):
        if self.current is not None:
            self.current["name"] += data

    def handle_endtag(self, tag):
        if tag == "a" and self.current is not None:
            self.current["name"] = self.current["name"].strip()
            self.rows.append(self.current)
            self.current = None


def fetch_bytes(url, limit=32 * 1024 * 1024):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read(limit + 1)
                length = response.headers.get("Content-Length")
            if len(payload) > limit:
                raise ValueError("Public metadata/frame exceeds the download size limit")
            if length is not None and len(payload) != int(length):
                raise OSError("Incomplete HTTP response")
            return payload
        except (OSError, urllib.error.URLError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class DriveDownloadFormParser(HTMLParser):
    """Read Google's anonymous file-download confirmation form, never links."""
    def __init__(self):
        super().__init__()
        self.forms = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.current = dict(action=attrs.get("action", ""),
                                method=attrs.get("method", "get").lower(), fields={})
        elif tag == "input" and self.current is not None:
            if attrs.get("type", "").lower() == "hidden" and "name" in attrs:
                name = attrs["name"]
                if name in self.current["fields"]:
                    self.current["method"] = "invalid"  # ambiguous form
                self.current["fields"][name] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form" and self.current is not None:
            self.forms.append(self.current)
            self.current = None


def fetch_drive_payload(file_id):
    if not re.fullmatch(r"[-\w]+", file_id):
        raise ValueError("Invalid Google Drive file ID")
    payload = fetch_bytes("https://drive.google.com/uc?export=download&id=" + file_id)
    if not payload.lstrip().startswith(b"<"):
        return payload
    parser = DriveDownloadFormParser()
    parser.feed(payload.decode("utf-8", errors="replace"))
    for form in parser.forms:
        fields = form["fields"]
        if (form["method"] != "get"
                or form["action"] not in ("https://drive.usercontent.google.com/download",
                                          "https://drive.google.com/uc")
                or fields.get("id") != file_id
                or fields.get("export") != "download"
                or not re.fullmatch(r"[-\w]+", fields.get("confirm", ""))
                or set(fields) - {"id", "export", "confirm", "uuid"}):
            continue
        if "uuid" in fields and not re.fullmatch(r"[-\w]+", fields["uuid"]):
            continue
        # Follow one official confirmation for the same public file. The
        # caller still validates its real file format before publication.
        return fetch_bytes(form["action"] + "?" + urllib.parse.urlencode(fields))
    return payload  # quota/error pages remain invalid and are never published


def drive_index(folder_id, cache):
    if not re.fullmatch(r"[-\w]+", folder_id):
        raise ValueError("Invalid Google Drive folder ID")
    path = cache / "indexes" / (folder_id + ".json")
    if path.is_file():
        rows = read_json(path)
    else:
        parser = DriveIndexParser()
        parser.feed(fetch_bytes("https://drive.google.com/embeddedfolderview?id=" + folder_id).decode("utf-8"))
        rows = parser.rows
        if not rows:
            raise ValueError(f"No public entries in Drive folder {folder_id}; see the rclone alternative in docs/datasets.md")
        write_json(path, rows)
    by_name = {}
    for row in rows:
        name = row["name"]
        if not name or name in (".", "..") or any(char in name for char in "/\\:") or name in by_name:
            raise ValueError(f"Unsafe or duplicate Drive entry: {name!r}")
        if not re.fullmatch(r"[-\w]+", row["id"]):
            raise ValueError("Invalid Google Drive file ID")
        by_name[name] = row
    return by_name


def validate_drive_file(path):
    """Reject error pages and truncated/corrupt PNG, NPY, or JSON payloads."""
    if path.suffix == ".json":
        read_json(path)
        return
    data = path.read_bytes()
    if path.suffix == ".png":
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Expected PNG, received an error page or invalid file: {path}")
        offset, chunks = 8, []
        while offset + 12 <= len(data):
            size = struct.unpack_from(">I", data, offset)[0]
            end = offset + 12 + size
            if end > len(data):
                raise ValueError(f"Truncated PNG: {path}")
            kind = data[offset + 4:offset + 8]
            crc = struct.unpack_from(">I", data, end - 4)[0]
            if zlib.crc32(data[offset + 4:end - 4]) != crc:
                raise ValueError(f"PNG checksum mismatch: {path}")
            chunks.append(kind)
            offset = end
            if kind == b"IEND":
                break
        if not chunks or chunks[0] != b"IHDR" or chunks[-1] != b"IEND" or b"IDAT" not in chunks or offset != len(data):
            raise ValueError(f"Incomplete PNG: {path}")
    elif path.suffix == ".npy":
        if not data.startswith(b"\x93NUMPY") or len(data) < 10:
            raise ValueError(f"Expected NumPy file, received an error page or invalid file: {path}")
        version = tuple(data[6:8])
        if version == (1, 0):
            offset, size = 10, struct.unpack_from("<H", data, 8)[0]
        elif version in ((2, 0), (3, 0)) and len(data) >= 12:
            offset, size = 12, struct.unpack_from("<I", data, 8)[0]
        else:
            raise ValueError(f"Unsupported NumPy header: {path}")
        header = ast.literal_eval(data[offset:offset + size].decode("latin1"))
        dtype = re.fullmatch(r"[<>=|][fiu]([1-9][0-9]*)", header["descr"])
        shape = header["shape"]
        if not dtype or not isinstance(shape, tuple) or not shape or any(not isinstance(n, int) or n <= 0 for n in shape):
            raise ValueError(f"Invalid depth array type/shape: {path}")
        if len(data) != offset + size + math.prod(shape) * int(dtype.group(1)):
            raise ValueError(f"Truncated depth array: {path}")
    else:
        raise ValueError(f"Unexpected DyCheck file type: {path}")


def download_drive_file(file_id, relative, data_root, cache):
    destination = safe_target(data_root / "dycheck", relative)
    receipt = safe_target(cache / "files", relative + ".json")
    if destination.is_file() and receipt.is_file():
        old = read_json(receipt)
        if old.get("id") == file_id:
            try:
                verify(destination, old["bytes"], old["sha256"])
                validate_drive_file(destination)
                return
            except (ValueError, OSError, SyntaxError, KeyError, struct.error):
                pass  # Repair a corrupt cached file by downloading to a new temporary file.
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".part" + destination.suffix)
    if temporary.is_symlink():
        raise ValueError(f"Refusing temporary symlink: {temporary}")
    for attempt in range(5):
        payload = fetch_drive_payload(file_id)
        temporary.unlink(missing_ok=True)
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
            validate_drive_file(temporary)
        except (ValueError, SyntaxError, KeyError, TypeError, struct.error):
            temporary.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
            continue
        temporary.replace(destination)
        write_json(receipt, dict(id=file_id, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        return


def prepare_dycheck(data_root, download_dir, protocol, workers):
    cache = download_dir / "dycheck"
    scenes = drive_index(DYCHECK_FOLDER, cache)
    for scene in protocol["scenes"]["dycheck"]:
        folder = drive_index(scenes[scene]["id"], cache)
        for name in ("dataset.json", "metadata.json", "extra.json"):
            download_drive_file(folder[name]["id"], scene + "/" + name, data_root, cache)
        local = data_root / "dycheck" / scene
        dataset, metadata, extra = (read_json(local / name) for name in ("dataset.json", "metadata.json", "extra.json"))
        factor = int(extra["factor"])
        if factor <= 0:
            raise ValueError(f"Invalid DyCheck factor: {scene}")
        frame_ids = [frame for frame in dataset["ids"] if int(metadata[frame]["camera_id"]) == 0]
        if not set(protocol["input_frames"]["dycheck"][scene]).issubset(frame_ids):
            raise ValueError(f"Official DyCheck metadata lacks benchmark frames: {scene}")
        camera = drive_index(folder["camera"]["id"], cache)
        rgb_scales = drive_index(folder["rgb"]["id"], cache)
        depth_scales = drive_index(folder["depth"]["id"], cache)
        rgb = drive_index(rgb_scales[f"{factor}x"]["id"], cache)
        depth = drive_index(depth_scales[f"{factor}x"]["id"], cache)
        tasks = []
        # Keep all original camera JSON files referenced by the unchanged dataset.json.
        for frame in dataset["ids"]:
            tasks.append((camera[frame + ".json"]["id"], f"{scene}/camera/{frame}.json"))
        # Preserve every camera-0 RGB/depth pair at the official evaluation factor.
        for frame in frame_ids:
            tasks.extend([
                (rgb[frame + ".png"]["id"], f"{scene}/rgb/{factor}x/{frame}.png"),
                (depth[frame + ".npy"]["id"], f"{scene}/depth/{factor}x/{frame}.npy"),
            ])
        print(f"DyCheck/{scene}: {len(frame_ids)} camera-0 RGB/depth pairs and {len(dataset['ids'])} camera JSON files", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda item: download_drive_file(*item, data_root, cache), tasks))
        write_json(cache / (scene + ".manifest.json"), dict(folder_id=scenes[scene]["id"], factor=factor,
                   camera0_frames=frame_ids, files=[dict(id=file_id, relative_path=name) for file_id, name in tasks]))


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty required input: {path}")


def check_dataset(name, root, protocol):
    """CPU-only coverage check; the evaluators still validate calibration/values."""
    base = root / name
    frames = protocol["input_frames"].get(name, {})
    for scene in protocol["scenes"][name]:
        folder = base / scene
        selected = frames.get(scene, [])
        paths = []
        if name == "hiroom":
            folder = base / "data" / scene
            paths = [base / "selected_scene_list_val.txt", folder / "cam_K.npy",
                     base / "fused_pcd" / ("-".join(Path(scene).parts[-3:]) + ".ply")]
            for frame in selected:
                stem = Path(frame).stem
                paths.extend([folder / "image" / frame, folder / "depth" / (stem + ".png"),
                              folder / "pose" / (stem + ".npy"), folder / "aliasing_mask" / (stem + ".png")])
        elif name == "eth3d":
            paths = [folder / "dslr_calibration_jpg" / filename for filename in ("images.txt", "cameras.txt")]
            paths.append(folder / "combined_mesh.ply")
            for frame in selected:
                paths.extend([folder / "images" / frame, folder / "ground_truth_depth" / frame])
                if frame not in protocol["eth3d_optional_occlusion"][scene]:
                    paths.append(folder / "masks_for_images" / Path(frame).with_suffix(".png"))
        elif name == "7scenes":
            folder = base / "7Scenes" / scene / ("seq-02" if scene == "stairs" else "seq-01")
            paths = [base / "7Scenes" / "meshes" / (scene + ".ply")]
            for index in range(500 if scene == "stairs" else 1000):
                paths.extend(folder / f"frame-{index:06d}.{suffix}" for suffix in ("color.png", "depth.png", "pose.txt"))
        elif name == "scannetpp":
            images = folder / "merge_dslr_iphone"
            paths = [folder / "scans" / "mesh_aligned_0.05.ply"]
            paths.extend(images / "colmap/sparse_render_rgb" / (stem + ".bin") for stem in ("cameras", "images", "points3D"))
            for frame in selected:
                paths.extend([images / "images" / frame, images / "render_depth" / Path(frame).with_suffix(".png").name])
        elif name == "dtu64":
            for frame in selected:
                paths.extend([folder / "image" / frame, base / "Cameras" / f"{int(Path(frame).stem):08d}_cam.txt"])
        elif name == "dtu":
            images = sorted((base / "Rectified" / scene).glob("*.png"))
            if len(images) != 49:
                raise ValueError(f"DTU/{scene}: expected 49 public benchmark views, got {len(images)}")
            paths.extend(images)
            number = int(scene[4:])
            paths.extend([base / "Points/stl" / f"stl{number:03d}_total.ply",
                          base / "SampleSet/mvs_data/ObsMask" / f"ObsMask{number}_10.mat",
                          base / "SampleSet/mvs_data/ObsMask" / f"Plane{number}.mat"])
            for image in images:
                index = int(image.name.split("_")[1]) - 1
                paths.append(base / "Cameras" / f"{index:08d}_cam.txt")
                paths.append(base / "depth_raw/Depths" / scene / f"depth_visual_{index:04d}.png")
        elif name == "nrgbd":
            images = sorted((folder / "images").glob("img*.png"), key=lambda p: int(p.stem[3:]))
            depths = sorted((folder / "depth").glob("depth*.png"), key=lambda p: int(p.stem[5:]))
            rows = [line.split() for line in (folder / "poses.txt").read_text().splitlines() if line.strip()]
            if not images or len(rows) != 4 * len(images) or len(depths) != len(images) or any(len(row) != 4 for row in rows):
                raise ValueError(f"NRGBD/{scene}: keep complete, matching RGB/depth/poses.txt")
            if [int(p.stem[3:]) for p in images] != [int(p.stem[5:]) for p in depths]:
                raise ValueError(f"NRGBD/{scene}: RGB/depth indices differ")
            paths.extend([*images, *depths, folder / "poses.txt"])
            paths.extend(folder / "images" / frame for frame in selected)
        elif name == "sintel":
            for frame in selected:
                paths.extend([base / "training/final" / scene / frame,
                              base / "training/depth" / scene / Path(frame).with_suffix(".dpt"),
                              base / "training/camdata_left" / scene / Path(frame).with_suffix(".cam")])
        elif name == "dycheck":
            dataset, metadata, extra = (read_json(folder / filename) for filename in ("dataset.json", "metadata.json", "extra.json"))
            camera0 = [frame for frame in dataset["ids"] if int(metadata[frame]["camera_id"]) == 0]
            if not set(selected).issubset(camera0):
                raise ValueError(f"DyCheck/{scene}: missing camera-0 benchmark IDs")
            for frame in selected:
                paths.extend([folder / "camera" / (frame + ".json"), folder / "rgb" / f"{int(extra['factor'])}x" / (frame + ".png"),
                              folder / "depth" / f"{int(extra['factor'])}x" / (frame + ".npy")])
        elif name == "tum_dynamic":
            paths = [folder / "groundtruth.txt", folder / "rgb.txt", folder / "depth.txt"]
            for filename in ("rgb.txt", "depth.txt"):
                for line in (folder / filename).read_text().splitlines():
                    if line.strip() and not line.lstrip().startswith("#"):
                        fields = line.split()
                        paths.append(safe_target(folder, fields[1]))
        for path in paths:
            require_file(path)
    print(f"OK {name}: required inputs for {len(protocol['scenes'][name])} scenes", flush=True)


def check_eth3d_support(root, protocol):
    manifest = read_json(root / "manifest.json")
    if manifest["protocol"] != "eth3d-full-gt-support-v2":
        raise ValueError("Unexpected ETH3D support protocol")
    expected = {(scene, image) for scene, images in protocol["input_frames"]["eth3d"].items() for image in images}
    rows = manifest["frames"]
    observed = [(row["scene"], row["image"]) for row in rows]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("ETH3D support must cover every calibrated benchmark view exactly once")
    for row in rows:
        path = safe_target(root, row["mask"])
        verify(path, sha256=row["mask_sha256"])
    print(f"OK ETH3D reconstruction support: {len(rows)} verified masks", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, help="archives, receipts and Drive indexes; defaults to DATA_ROOT/../dataset-downloads")
    parser.add_argument("--eth3d-support-root", type=Path, help="also verify the complete generated ETH3D support manifest and mask hashes")
    parser.add_argument("--workers", type=int, default=4, help="parallel DyCheck file downloads")
    parser.add_argument("--check-only", action="store_true", help="offline check of all loader-required paths/metadata; no downloads or writes")
    parser.add_argument("--dry-run", action="store_true", help="print sources and destinations without downloads or writes")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.check_only and args.dry_run:
        parser.error("--check-only and --dry-run are mutually exclusive")
    root = args.data_root.resolve()
    download_dir = (args.download_dir or root.parent / "dataset-downloads").resolve()
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    protocol = read_json(ROOT / "configs/benchmark_frames.json")
    entries = archive_plan(selected)
    if args.dry_run:
        print(json.dumps(dict(data_root=str(root), download_dir=str(download_dir), archives=entries,
              dycheck=(dict(public_folder="https://drive.google.com/drive/folders/" + DYCHECK_FOLDER,
                            scope="all camera-0 RGB/depth at extra.factor; complete original camera JSON and scene JSON metadata")
                       if "dycheck" in selected else None)), indent=2))
        return
    if not args.check_only:
        if entries and shutil.which("curl") is None:
            parser.error("curl is required to download the archives")
        for entry in entries:
            archive, sha256 = download_archive(entry, download_dir)
            extract_archive(archive, root / entry["extract_to"], download_dir / (entry["filename"] + ".extracted.json"), sha256)
        if "dycheck" in selected:
            prepare_dycheck(root, download_dir, protocol, args.workers)
    failures = []
    for name in selected:
        try:
            check_dataset(name, root, protocol)
        except (OSError, ValueError, KeyError) as error:
            failures.append(name)
            print(f"FAILED {name}: {error}", flush=True)
    if args.eth3d_support_root is not None:
        try:
            check_eth3d_support(args.eth3d_support_root.resolve(), protocol)
        except (OSError, ValueError, KeyError) as error:
            failures.append("eth3d-support")
            print(f"FAILED eth3d-support: {error}", flush=True)
    if failures:
        raise SystemExit("Incomplete datasets: " + ", ".join(failures))
    if "eth3d" in selected and args.eth3d_support_root is None:
        print("Next: python eth3d_support.py --data-root " + str(root), flush=True)


if __name__ == "__main__":
    main()
