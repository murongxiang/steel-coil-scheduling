import sys
from _bootstrap import *  # noqa: F401,F403
from steel_coil_scheduling.experiments import gantt

if __name__ == "__main__":
    sys.argv = ["gantt"] + sys.argv[1:]
    gantt.main()
