"""Package a fresh local clone of the committed project without .git metadata."""

import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ml.h1 import validate
from ml.h1_data import SUB


def main():
    validate()
    project = SUB.parent.parent
    members = [".gitignore", "README.md", "submission", "FULL_CODE"]
    if (project / "LICENSE").is_file():
        members.append("LICENSE")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", *members], cwd=project
    ).strip():
        raise SystemExit(
            "Commit the intended tracked changes before packaging the fresh clone."
        )
    target = project / "M1887_H1.zip"
    temporary = target.with_suffix(".zip.tmp")
    with TemporaryDirectory() as directory:
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--local",
                "--no-hardlinks",
                str(project),
                directory,
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "archive",
                "--format=zip",
                "--output",
                str(temporary),
                "HEAD",
                "--",
                *members,
            ],
            cwd=directory,
            check=True,
        )
    with ZipFile(temporary) as archive:
        names = archive.namelist()
        allowed = {"README.md", ".gitignore", "LICENSE", "submission", "FULL_CODE"}
        if {
            n.split("/")[0] for n in names
        } - allowed or "FULL_CODE/setup.bat" not in names:
            raise ValueError("Unexpected project layout in committed tree")
        if (
            archive.read("submission/H1_predictions.csv").splitlines()
            != SUB.read_bytes().splitlines()
        ):
            raise ValueError("Committed predictions differ from validated predictions")
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    temporary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
