import sys  # Usado para manipular argumentos da linha de comando
import time  # Usado para controlar o tempo de execução
import numpy as np

import retro  # ambiente do jogo Sonic
import torch  # usada para criar e treinar redes neurais
import torch.nn as nn  # Módulo do PyTorch para definir redes neurais
import torch.nn.functional as F

from wrappers import wrap_sonic


# Same as duel_dqn.py model (you can make model.py to avoid duplication.)
class model(nn.Module):
    def __init__(self, n_frame, n_action, device):  # Construtor da classe
        super(model, self).__init__()
        self.layer1 = nn.Conv2d(n_frame, 32, 8, 4)
        self.layer2 = nn.Conv2d(32, 64, 3, 1)
        self.fc = nn.Linear(20736, 512)
        self.q = nn.Linear(512, n_action)
        self.v = nn.Linear(512, 1)

        self.device = device
        self.seq = nn.Sequential(self.layer1, self.layer2, self.fc, self.q, self.v)

        self.seq.apply(init_weights)

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x).to(self.device)
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = x.view(-1, 20736)
        x = F.relu(self.fc(x))
        adv = self.q(x)
        v = self.v(x)
        q = v + (adv - adv.mean(-1, keepdim=True))
        return q


def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


def arrange(s):
    if not isinstance(s, np.ndarray):
        s = np.array(s)
    assert len(s.shape) == 3
    ret = np.transpose(s, (2, 0, 1))
    return np.expand_dims(ret, 0)


if __name__ == "__main__":
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "sonic_q2.pth"
    print(f"Load ckpt from {ckpt_path}")
    n_frame = 4

    # Criando o ambiente do Sonic
    env = retro.make(game='SonicTheHedgehog-Genesis', state='GreenHillZone.Act1')
    env = wrap_sonic(env)

    # Configuração otimizada de device
    if torch.cuda.is_available():
        device = "cuda"
        torch.backends.cudnn.benchmark = True  # Otimização para inferência
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Usando dispositivo: {device}")

    # Inicialização do modelo
    q = model(n_frame, env.action_space.n, device).to(device)

    # Carregamento otimizado do modelo
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
        q.load_state_dict(checkpoint)
        print("Modelo carregado com sucesso!")
    except FileNotFoundError:
        print(f"Erro: Arquivo {ckpt_path} não encontrado!")
        sys.exit(1)
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        sys.exit(1)

    q.eval()  # Coloca o modelo em modo de avaliação

    # Variáveis de controle
    total_score = 0.0
    done = False
    s = arrange(env.reset())
    step_count = 0
    start_time = time.time()

    # Pré-aloca tensor para evitar conversões repetidas
    if device == "cuda":
        torch.cuda.empty_cache()  # Limpa cache da GPU

    print("Iniciando avaliação...")
    print("=" * 50)

    try:
        while not done:
            env.render()

            # Inferência otimizada
            with torch.no_grad():
                q_values = q(s)
                a = q_values.argmax().item()

            s_prime, r, done, info = env.step(a)
            #alva o último info
            last_info = info

            s_prime = arrange(s_prime)
            total_score += r
            s = s_prime
            step_count += 1

            # Controle de velocidade mais eficiente
            time.sleep(0.014)  # Controla a velocidade de reprodução

            # Logging a cada 100 steps para monitoramento
            if step_count % 100 == 0:
                x_pos = info.get('x', 0)
                stage = info.get('zone', 0)  #Mostra o stage
                print(f"Step {step_count}: Posição X = {x_pos}, Stage = {stage}, Score = {total_score:.2f}")

    except KeyboardInterrupt:
        print("\nAvaliação interrompida pelo usuário")
        done = True

    # Cálculo do tempo total
    end_time = time.time()
    total_time = end_time - start_time

    # Extraindo informações finais do jogo de forma segura
    x_pos = last_info.get('x', 0)
    score = last_info.get('score', 0)
    rings = last_info.get('rings', 0)
    lives = last_info.get('lives', 0)
    stage = last_info.get('act', 0)  #Stage max alcançado

    # Estatísticas adicionais
    steps_per_second = step_count / total_time if total_time > 0 else 0
    reward_per_step = total_score / step_count if step_count > 0 else 0

    # Relatório final
    print("=" * 50)
    print(f"RESULTADO FINAL:")
    print(f"Stage: {stage}")
    print(f"Total score (reward): {total_score:.2f}")
    print(f"Game score: {score}")
    print(f"Posição X final: {x_pos}")
    print(f"Anéis coletados: {rings}")
    print(f"Vidas restantes: {lives}")
    print(f"Steps totais: {step_count}")
    print(f"Tempo total: {total_time:.2f} segundos")
    print(f"Steps por segundo: {steps_per_second:.2f}")
    print(f"Reward médio por step: {reward_per_step:.4f}")
    print("=" * 50)

    # Limpeza de recursos
    env.close()

    if device == "cuda":
        torch.cuda.empty_cache()