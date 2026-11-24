import sys
from _bootstrap import *  # noqa: F401,F403
from steel_coil_scheduling.experiments import scale_run

if __name__ == "__main__":
    sys.argv = ["scale_run"] + sys.argv[1:]
    scale_run.main()
