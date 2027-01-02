"""Pass a build-relative input path to the Hexagon Clang driver."""

import os
import subprocess
import sys


def main():
    command = sys.argv[1:]
    # CMake's Clang object rule ends in -c <SOURCE>. Keep the working
    # directory and all other arguments, including depfile paths, intact.
    if command[-2:-1] == ["-c"] and os.path.isabs(command[-1]):
        try:
            source = os.path.relpath(command[-1])
        except ValueError:
            # Windows builds can put the input and build directory on different drives.
            pass
        else:
            command[-1] = source.replace(os.sep, "/")
            if command[-1].startswith("-"):
                command[-1] = "./" + command[-1]

    if os.name == "nt":
        return subprocess.call(command)
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
