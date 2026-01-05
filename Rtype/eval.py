import time
import retro
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from wrappers import wrap_rtype


class DuelDQN(nn.Module):
    def __init__(self, n_frame, n_action, device):
        super().__init__()
        # Arquitetura idêntica ao duel_dqn.py
        self.conv1 = nn.Conv2d(n_frame, 32, 8, 4, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, 1, padding=1)

        # Calcular o tamanho correto da saída das convoluções
        with torch.no_grad():
            conv_out = self._forward_conv(torch.zeros(1, n_frame, 84, 84))
            self.conv_out_size = conv_out.view(-1).shape[0]

        self.fc = nn.Linear(self.conv_out_size, 512)
        self.advantage = nn.Linear(512, n_action)
        self.value = nn.Linear(512, 1)
        self.device = device

        # Inicialização idêntica
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')

    def _forward_conv(self, x):
        return F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x).to(self.device)

        x = self._forward_conv(x)
        x = F.relu(self.fc(x.view(x.size(0), -1)))
        adv, val = self.advantage(x), self.value(x)
        return val + adv - adv.mean(dim=1, keepdim=True)


def arrange(s):
    if isinstance(s, torch.Tensor):
        return s
    return np.expand_dims(np.transpose(np.array(s), (2, 0, 1)), 0)


def evaluate(model_path, episodes=1, render=True):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Usando dispositivo: {device}")

    env = wrap_rtype(retro.make('RType-Sms'))

    # Load model
    model = DuelDQN(4, env.action_space.n, device).to(device)

    # Carregar o checkpoint corretamente
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Verificar se é um checkpoint completo ou apenas o state_dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Carregado checkpoint do episódio: {checkpoint.get('episode', 'unknown')}")
        print(f"Epsilon no momento do save: {checkpoint.get('eps', 'unknown')}")
    else:
        # Se for apenas o state_dict (como no final do treinamento)
        model.load_state_dict(checkpoint)

    model.eval()

    scores = []
    for ep in range(episodes):
        state = arrange(env.reset())
        score, steps = 0, 0

        while True:
            with torch.no_grad():
                action = model(state).argmax().item()

            if render:
                env.render()
                time.sleep(0.02)

            state, reward, done, info = env.step(action)
            state = arrange(state)
            score += reward
            steps += 1

            if done:
                break

        scores.append(score)
        print(f"Episode {ep + 1}: Score {score:.1f}, Steps {steps}")

    print(f"\nMédia: {np.mean(scores):.1f} ± {np.std(scores):.1f}")
    env.close()
    return scores


if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "rtype_final_5.pth"
    evaluate(model_path)