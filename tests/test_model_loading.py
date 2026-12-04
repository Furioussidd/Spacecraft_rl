from numpy.testing import assert_allclose
import torch
from stable_baselines3 import PPO

from spacecraft_rl.environment import SpacecraftEnv
from spacecraft_rl.experiments import load_policy_for_evaluation


def refuse_unpickle():
    raise RuntimeError("This training schedule must not be deserialized for inference")


class TrainingSchedule:
    def __call__(self, progress):
        return 0.0003

    def __reduce__(self):
        return refuse_unpickle, ()


def test_evaluation_skips_training_function_pickles_and_preserves_weights(tmp_path):
    torch.set_num_threads(1)
    env = SpacecraftEnv()
    model = PPO("MlpPolicy", env, learning_rate=TrainingSchedule(),
                clip_range=TrainingSchedule(), n_steps=50, batch_size=50, seed=9)
    observation, _ = env.reset(seed=10)
    expected = model.predict(observation, deterministic=True)[0]
    model.save(tmp_path / "model")
    loaded = load_policy_for_evaluation(tmp_path / "model")
    assert_allclose(loaded.predict(observation, deterministic=True)[0], expected, atol=1e-7)
    for key, value in model.policy.state_dict().items():
        assert torch.equal(loaded.policy.state_dict()[key], value)
