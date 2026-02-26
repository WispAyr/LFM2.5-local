"""
LFM2.5 Mesh — Entry point.

    python -m mesh --name Mac-1 --mlx-port 8080 --mesh-port 5200
"""

from .agent import main

if __name__ == "__main__":
    main()
