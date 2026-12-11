#!/usr/bin/env python3
"""
Compile ur10e_ifarlab_cell.urdf.xacro into a self-contained, portable URDF package
with all referenced meshes copied into ./meshes/ using relative paths.

Usage:
  python3 export_portable_urdf.py --gripper vgc10   # -> ur10e_ifarlab_vgc10.urdf
  python3 export_portable_urdf.py --gripper 2fg7    # -> ur10e_ifarlab_cell.urdf
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

from ament_index_python.packages import get_package_share_directory

EXPORT_DIR = Path("/home/emirhan/isaac_ur10e_export")
XACRO_FILE = EXPORT_DIR / "ur10e_ifarlab_cell.urdf.xacro"
MESHES_DIR = EXPORT_DIR / "meshes"


def resolve_mesh_uri(uri: str) -> tuple[Path, str]:
    raw = uri.strip()
    if raw.startswith("package://"):
        rest = raw[len("package://"):]
        pkg_name, rel_path = rest.split("/", 1)
        pkg_share = Path(get_package_share_directory(pkg_name))
        abs_path = (pkg_share / unquote(rel_path)).resolve()
        subpath = f"{pkg_name}/{unquote(rel_path)}"
        return abs_path, subpath

    if raw.startswith("file://"):
        path_str = unquote(raw[len("file://"):])
        while path_str.startswith("//"):
            path_str = path_str[1:]
        abs_path = Path(path_str).resolve()
        parts = abs_path.parts
        if "src" in parts:
            idx = parts.index("src")
            subpath = "/".join(parts[idx + 1:])
        elif "share" in parts:
            idx = parts.index("share")
            subpath = "/".join(parts[idx + 1:])
        else:
            h = hashlib.md5(str(abs_path).encode()).hexdigest()[:8]
            subpath = f"external/{h}_{abs_path.name}"
        return abs_path, subpath

    abs_path = Path(raw).resolve()
    return abs_path, f"local/{abs_path.name}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper", choices=["vgc10", "2fg7"], default="vgc10")
    args = parser.parse_args()

    if args.gripper == "vgc10":
        out_urdf = EXPORT_DIR / "ur10e_ifarlab_vgc10.urdf"
        xacro_args = ["use_gripper:=false", "use_vacuum_gripper:=true", "use_fake_hardware:=true"]
    else:
        out_urdf = EXPORT_DIR / "ur10e_ifarlab_cell.urdf"
        xacro_args = ["use_gripper:=true", "use_vacuum_gripper:=false", "use_fake_hardware:=true"]

    cmd = ["xacro", str(XACRO_FILE)] + xacro_args
    print(f"[1/3] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("XACRO FAILED:\n", proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)

    root = ET.fromstring(proc.stdout)
    MESHES_DIR.mkdir(parents=True, exist_ok=True)

    copied = {}
    missing = []

    print("[2/3] Collecting meshes and rewriting paths to relative...")
    for mesh_elem in root.iter("mesh"):
        uri = mesh_elem.get("filename")
        if not uri:
            continue
        abs_path, subpath = resolve_mesh_uri(uri)
        if not abs_path.exists():
            missing.append((uri, str(abs_path)))
            continue

        rel_target = f"meshes/{subpath}"
        dst_path = EXPORT_DIR / rel_target
        if abs_path not in copied:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if not dst_path.exists():
                shutil.copy2(abs_path, dst_path)
            copied[abs_path] = rel_target
        mesh_elem.set("filename", copied[abs_path])

    if missing:
        print("WARNING: Missing mesh files:", file=sys.stderr)
        for uri, resolved in missing:
            print(f"  - {uri} -> {resolved}", file=sys.stderr)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_urdf, encoding="utf-8", xml_declaration=True)

    joints = [(j.get("name"), j.get("type")) for j in root.findall("joint")]
    non_fixed = [j for j in joints if j[1] != "fixed"]
    links = [l.get("name") for l in root.findall("link")]

    print(f"[3/3] Export complete: {out_urdf}")
    print(f"      Total links       : {len(links)}")
    print(f"      Total joints      : {len(joints)} (non-fixed: {len(non_fixed)})")
    print(f"      Unique meshes     : {len(copied)} (missing: {len(missing)})")
    print("      Non-fixed joints  :")
    for name, jtype in non_fixed:
        print(f"        - {name} ({jtype})")


if __name__ == "__main__":
    main()
