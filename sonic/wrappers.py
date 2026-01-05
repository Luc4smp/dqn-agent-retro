import numpy as np
import cv2
from collections import deque


class NoopResetEnv:
    """Inicializa por alguns segundos garantindo que o sonic fique parado no loading"""

    def __init__(self, env, noop_max=30):
        self.env = env
        self.noop_max = noop_max
        # No-op para Sonic é a ação 0 (sem movimento)
        self.noop_action = 0

    def reset(self, **kwargs):
        """Reseta o ambiente"""
        obs = self.env.reset(**kwargs)
        noops = np.random.randint(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, done, _ = self.env.step(self.noop_action)
            if done:
                obs = self.env.reset(**kwargs)
        return obs

    def step(self, action):
        return self.env.step(action)

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class EpisodicLifeSonic:
    def __init__(self, env):
        self.env = env
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        """Identifica se o jogo acabou ou não"""
        obs, reward, done, info = self.env.step(action)
        self.was_real_done = done  # verifica se fim de jogo
        lives = info.get("lives", 0)  # verifica se vidas = 0
        if 0 < lives < self.lives:
            done = True
        self.lives = lives
        return obs, reward, done, info

    def reset(self, **kwargs):
        """Se foi game over, reseta"""
        if self.was_real_done:
            obs = self.env.reset(**kwargs)
        else:
            obs, _, _, info = self.env.step(0)
            self.lives = info.get("lives", 0)
        return obs

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class MaxAndSkipEnv:
    def __init__(self, env, skip=4):
        self.env = env
        self._obs_buffer = deque(maxlen=2)
        self._skip = skip

    def step(self, action):
        """Pula alguns frames para otimizar"""
        total_reward = 0.0
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            self._obs_buffer.append(obs)
            total_reward += reward
            if done:
                break

        # Pega os dois últimos frames e compara
        if len(self._obs_buffer) == 2:
            max_frame = np.maximum(self._obs_buffer[0], self._obs_buffer[1])
        else:
            max_frame = obs

        return max_frame, total_reward, done, info

    def reset(self, **kwargs):
        self._obs_buffer.clear()
        obs = self.env.reset(**kwargs)
        self._obs_buffer.append(obs)
        return obs

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class WarpFrame:
    """Define tamanho da 'tela'"""

    def __init__(self, env, width=84, height=84):
        self.env = env
        self.width = width
        self.height = height
        self.observation_space = type('ObservationSpace', (), {
            'shape': (height, width, 1),
            'dtype': np.uint8
        })()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._process_frame(obs), reward, done, info

    def reset(self, **kwargs):
        return self._process_frame(self.env.reset(**kwargs))

    def _process_frame(self, frame):
        # RGB para escala de cinza
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        # Redimensiona
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        # Dimensão de canal, por conta de compatibilidade
        return frame[:, :, None]

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class FrameStack:
    """Garante que o agente vai receber a imagem a cada 1+k frames,
    para que o agente tenha a mínima percepção de que ocorreu passagem de tempo/movimento"""

    def __init__(self, env, k=4):
        self.env = env
        self.k = k  # número de frames
        self.frames = deque(maxlen=k)
        shape = env.observation_space.shape
        self.observation_space = type('ObservationSpace', (), {
            'shape': (shape[0], shape[1], shape[2] * k),
            'dtype': np.uint8 if shape[2] == 1 else np.float32
        })()

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_observation()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_observation(), reward, done, info

    def _get_observation(self):
        return np.concatenate(list(self.frames), axis=2)

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class ScaledFloatFrame:
    def __init__(self, env):
        self.env = env

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._scale_observation(obs), reward, done, info

    def reset(self, **kwargs):
        return self._scale_observation(self.env.reset(**kwargs))

    def _scale_observation(self, obs):
        """Converte pixels de 0-255 para 0.0-1.0 (float32),
        redes neurais funcionam melhor com float32"""
        return np.array(obs, dtype=np.float32) / 255.0

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class SonicReward:
    def __init__(self, env):
        self.env = env
        self.prev_x = 0
        self.prev_score = 0
        self.prev_rings = 0
        self.max_pos = 0
        self.counter = 0

        # Cache para evitar recálculos
        self._reward_cache = {
            'forward_mult': 0.2,
            'ring_mult': 0.1,
            'score_mult': 0.05,
            'death_penalty': -5,
            'stuck_penalty': -0.5,
            'stuck_threshold': 100
        }

    def reset(self, **kwargs):
        self.prev_x = self.prev_score = self.prev_rings = 0
        self.max_pos = 0
        self.counter = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        # Extração otimizada de informações
        x_pos = info.get('x', 0)
        score = info.get('score', 0)
        rings = info.get('rings', 0)
        lives = info.get('lives', 3)

        # Cálculo otimizado de recompensas
        cache = self._reward_cache

        # Forward reward com limite
        forward_reward = max((x_pos - self.prev_x) * cache['forward_mult'], -cache['forward_mult'])
        #print(f"pos atual e antes: {x_pos} {self.prev_x}")

        # Ring e score rewards
        ring_reward = (rings - self.prev_rings) * cache['ring_mult']
        score_reward = (score - self.prev_score) * cache['score_mult']

        new_reward = forward_reward + ring_reward + score_reward

        # Sistema de punição por ficar parado otimizado
        if x_pos > self.max_pos:
            self.max_pos = x_pos
            self.counter = 0
        else:
            self.counter += 1

        if self.counter > cache['stuck_threshold']:
            new_reward += cache['stuck_penalty']

        # Punição por morte
        if done and lives <= 0:
            new_reward += cache['death_penalty']

        # Atualiza valores
        self.prev_x = x_pos
        self.prev_score = score
        self.prev_rings = rings

        #print(f"counter: {self.counter}")

        return obs, new_reward, done, info

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class SonicDiscretizer:
    def __init__(self, env):
        self.env = env
        buttons = ['B', 'A', 'MODE', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z']

        # Ações pré-computadas como arrays booleanos,
        # basicamente reduz o número de ações e junta as combinações de botões
        action_combos = [['LEFT'], ['RIGHT'], ['A'], ['RIGHT', 'A'], ['LEFT', 'A']]

        self._actions = []
        for combo in action_combos:
            action_array = np.zeros(len(buttons), dtype=bool)
            for button in combo:
                if button in buttons:  # Verificação de segurança
                    action_array[buttons.index(button)] = True
            self._actions.append(action_array)

        self.action_space = type('ActionSpace', (), {'n': len(self._actions)})()

    def step(self, action_idx):
        # Otimização para diferentes tipos de entrada
        if hasattr(action_idx, '__len__'):  # Lista ou array
            action_idx = int(np.argmax(action_idx))
        elif isinstance(action_idx, (np.integer, np.floating)):
            action_idx = int(action_idx)

        # Verificação de bounds
        action_idx = max(0, min(action_idx, len(self._actions) - 1))

        return self.env.step(self._actions[action_idx])

    def render(self, **kwargs):
        return self.env.render(**kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


def wrap_sonic(env):
    # Aplica wrappers de forma sequencial
    env = SonicDiscretizer(env)
    env = NoopResetEnv(env)
    env = MaxAndSkipEnv(env)
    env = EpisodicLifeSonic(env)
    env = SonicReward(env)
    env = WarpFrame(env)
    env = ScaledFloatFrame(env)
    env = FrameStack(env)

    return env