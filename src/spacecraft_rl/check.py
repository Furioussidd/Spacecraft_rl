"""Run the SB3 environment checker before attempting training."""

from stable_baselines3.common.env_checker import check_env
from .environment import SpacecraftEnv


def main():
    for mode in sorted(SpacecraftEnv.MODES):
        env = SpacecraftEnv(mode=mode)
        check_env(env, warn=True, skip_render_check=True)
        env.close()
        print(f"PASS: {mode}")


if __name__ == "__main__":
    main()

