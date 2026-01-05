import numpy as np
import cv2
from collections import deque


class NoopReset:
    def __init__(self, env, noop_max=10):
        self.env = env
        self.noop_max = noop_max
        # Pre-compute noop values para evitar random calls
        self._noop_counts = np.random.randint(1, noop_max + 1, size=1000)
        self._noop_idx = 0

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # Usar pre-computed values
        noop_count = self._noop_counts[self._noop_idx]
        self._noop_idx = (self._noop_idx + 1) % 1000

        for _ in range(noop_count):
            obs, _, done, _ = self.env.step(0)
            if done:
                obs = self.env.reset(**kwargs)
                break  # Sair do loop se done
        return obs

    def step(self, action):
        return self.env.step(action)

    def __getattr__(self, name):
        return getattr(self.env, name)


class MaxSkipEnv:
    def __init__(self, env, skip=4):
        self.env = env
        self._obs_buffer = None  # Será inicializado no primeiro frame
        self._buffer_idx = 0
        self._skip = skip
        self._initialized = False

    def step(self, action):
        total_reward = 0.0
        self._buffer_idx = 0

        for i in range(self._skip):
            obs, reward, done, info = self.env.step(action)

            # Inicializar buffer no primeiro frame
            if not self._initialized:
                h, w, c = obs.shape
                self._obs_buffer = np.empty((2, h, w, c), dtype=obs.dtype)
                self._initialized = True

            # Armazenar apenas os últimos 2 frames
            if i >= self._skip - 2:
                self._obs_buffer[self._buffer_idx] = obs
                self._buffer_idx = 1 - self._buffer_idx

            total_reward += reward
            if done:
                break

        # Max pooling otimizado
        if i >= 1 and self._initialized:  # Pelo menos 2 frames
            max_frame = np.maximum(self._obs_buffer[0], self._obs_buffer[1])
        else:
            max_frame = obs

        return max_frame, total_reward, done, info

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._buffer_idx = 0
        self._initialized = False  # Reset flag para reinicializar buffer se necessário
        return obs

    def __getattr__(self, name):
        return getattr(self.env, name)


class WarpFrame:
    def __init__(self, env, size=84):
        self.env = env
        self.size = size
        # Pre-compute resize parameters
        self._resize_interpolation = cv2.INTER_AREA

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._warp(obs), reward, done, info

    def reset(self, **kwargs):
        return self._warp(self.env.reset(**kwargs))

    def _warp(self, frame):
        # Conversão otimizada RGB->Gray usando pesos corretos
        if frame.ndim == 3:
            # Usar dot product para conversão RGB->Gray (mais rápido)
            gray = np.dot(frame, [0.299, 0.587, 0.114]).astype(np.uint8)
        else:
            gray = frame

        # Resize otimizado
        resized = cv2.resize(gray, (self.size, self.size),
                             interpolation=self._resize_interpolation)

        return resized[:, :, np.newaxis]

    def __getattr__(self, name):
        return getattr(self.env, name)


class FrameStack:
    def __init__(self, env, k=4):
        self.env = env
        self.k = k
        # Usar numpy array fixo ao invés de deque
        self._frames = None
        self._frame_idx = 0
        self._initialized = False

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)

        # Initialize frame buffer na primeira vez
        if not self._initialized:
            h, w, c = obs.shape
            self._frames = np.zeros((self.k, h, w, c), dtype=obs.dtype)
            self._initialized = True

        # Preencher buffer com frame inicial
        for i in range(self.k):
            self._frames[i] = obs
        self._frame_idx = 0

        return self._get_obs()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        # Circular buffer
        self._frames[self._frame_idx] = obs
        self._frame_idx = (self._frame_idx + 1) % self.k

        return self._get_obs(), reward, done, info

    def _get_obs(self):
        # Concatenação otimizada - reordenar índices para ordem correta
        indices = [(self._frame_idx + i) % self.k for i in range(self.k)]
        return np.concatenate([self._frames[i] for i in indices], axis=2)

    def __getattr__(self, name):
        return getattr(self.env, name)


class ScaledFloat:
    def __init__(self, env):
        self.env = env
        self._scale_factor = 1.0 / 255.0

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return (obs * self._scale_factor).astype(np.float32), reward, done, info

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return (obs * self._scale_factor).astype(np.float32)

    def __getattr__(self, name):
        return getattr(self.env, name)


class RTypeReward:
    def __init__(self, env, death_penalty=-5.0):
        self.env = env
        self.prev_score = 0
        self.steps = 0
        self.prev_lives = None  # Para detectar perda de vida

        # Constantes pre-computadas
        self._survival_bonus = 0.2
        self._score_multiplier = 0.001
        self._max_steps = 20000
        self._death_penalty = death_penalty

    def reset(self, **kwargs):
        self.prev_score = 0
        self.steps = 0
        self.prev_lives = None  # Reset lives tracking
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, original_reward, done, info = self.env.step(action)
        self.steps += 1

        # Inicializar lives na primeira execução
        if self.prev_lives is None:
            self.prev_lives = info.get('lives', 0)

        # Reward shaping
        reward = 0.0

        # Verificar death penalty
        current_lives = info.get('lives', 0)
        if current_lives < self.prev_lives:
            reward += self._death_penalty
            #print(f"Death detected! Lives: {self.prev_lives} -> {current_lives}, Penalty: {self._death_penalty}")
        self.prev_lives = current_lives

        # Reward original do jogo
        if original_reward != 0:
            reward += float(original_reward)
        else:
            # Survival bonus e score difference
            score = info.get('score', 0)
            score_diff = score - self.prev_score
            reward += self._survival_bonus + (score_diff * self._score_multiplier)
            self.prev_score = score

        # Early termination
        if self.steps >= self._max_steps:
            done = True

        return obs, reward, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class RTypeActions:
    def __init__(self, env):
        self.env = env

        # Pre-computar todas as ações como numpy arrays para melhor performance
        self.actions = np.array([
            [0, 0, 0, 0, 0, 0, 0, 0, 0],  # None
            [0, 0, 0, 0, 0, 0, 0, 1, 0],  # Right
            [0, 0, 0, 0, 0, 0, 1, 0, 0],  # Left
            [0, 0, 0, 0, 1, 0, 0, 0, 0],  # Up
            [0, 0, 0, 0, 0, 1, 0, 0, 0],  # Down
            [0, 0, 0, 0, 0, 0, 0, 0, 1],  # Shoot
            [0, 0, 0, 0, 0, 0, 0, 1, 1],  # Right+Shoot
            [0, 0, 0, 0, 0, 0, 1, 0, 1],  # Left+Shoot
            [0, 0, 0, 0, 1, 0, 0, 0, 1],  # Up+Shoot
            [0, 0, 0, 0, 0, 1, 0, 0, 1],  # Down+Shoot
            [0, 0, 0, 0, 1, 0, 0, 1, 1],  # Up+Right+Shoot
            [0, 0, 0, 0, 0, 1, 0, 1, 1],  # Down+Right+Shoot
            [0, 0, 0, 0, 1, 0, 1, 0, 1],  # Up+Left+Shoot
            [0, 0, 0, 0, 0, 1, 1, 0, 1],  # Down+Left+Shoot
            [1, 0, 0, 0, 0, 0, 0, 0, 1],  # Power-up+Shoot
        ], dtype=np.int8)

        self.action_space = type('ActionSpace', (), {'n': len(self.actions)})()

    def step(self, action):
        if hasattr(action, '__len__'):
            action = int(np.argmax(action))
        return self.env.step(self.actions[action])

    def __getattr__(self, name):
        return getattr(self.env, name)


def wrap_rtype(env):
    """Wrapper chain otimizado para R-Type"""
    wrapped = RTypeActions(env)
    wrapped = NoopReset(wrapped, noop_max=8)
    wrapped = MaxSkipEnv(wrapped, skip=4)
    wrapped = RTypeReward(wrapped)
    wrapped = WarpFrame(wrapped, size=84)
    wrapped = ScaledFloat(wrapped)
    wrapped = FrameStack(wrapped, k=4)
    return wrapped