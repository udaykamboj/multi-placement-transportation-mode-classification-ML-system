import argparse
import io
import zipfile


def walk(zf, pattern):
    return [n for n in zf.namelist() if pattern in n.lower()]


def head_zip(zf, name, n=3):
    with zf.open(name) as f:
        data = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
        return [next(data).strip() for _ in range(n)]


def cmd_inspect(args):
    zf = zipfile.ZipFile(args.zip)
    names = zf.namelist()
    print("total entries:", len(names))
    for pat in ("acc", "gyr", "mag", "label", "gps", "wifi", "pressur", "light"):
        hits = [n for n in names if pat.lower() in n.lower()]
        print(f"[{pat}] {len(hits)} ->", hits[:3])
    lab = walk(zf, "label")
    if lab:
        print("labels head:", head_zip(zf, lab[0]))
    for pat in ("acceleration", "gyroscope", "magnetometer"):
        hits = walk(zf, pat)
        if hits:
            print(f"[{pat}] head:", head_zip(zf, hits[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--zip", required=True)
    args = p.parse_args()
    if args.inspect:
        cmd_inspect(args)
        return


if __name__ == "__main__":
    main()