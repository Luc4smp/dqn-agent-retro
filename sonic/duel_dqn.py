import pickle
import random
from collections import deque
import retro
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
from torch.utils.tensorboard import SummaryWriter

from wrappers import wrap_sonic

# Ajustar o formato da imagem para o PyTorch
def arrange(s):
    if not isinstance(s, np.ndarray):
        s = np.array(s)
    assert len(s.shape) == 3
    ret = np.transpose(s, (2, 0, 1))
    return np.expand_dims(ret, 0)

# Buffer de Experiência (Replay Buffer)
class replay_memory(object):
    def __init__(self, N):
        self.memory = deque(maxlen=N)

    def push(self, transition):
        self.memory.append(transition)

    def sample(self, n):
        return random.sample(self.memory, n)

    def __len__(self):
        return len(self.memory)

# Arquitetura da Rede Neural
class model(nn.Module):
    def __init__(self, n_frame, n_action, device):
        super(model, self).__init__()

        # Camadas Convolucionais
        self.layer1 = nn.Conv2d(n_frame, 32, 8, 4)
        self.layer2 = nn.Conv2d(32, 64, 3, 1)

        # Camada Linear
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

        # Fórmula: Q = V + (A - média(A))
        # Subtrair a média estabiliza o aprendizado
        q = v + (adv - adv.mean(-1, keepdim=True))
        return q


def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


def train(q, q_target, memory, batch_size, gamma, optimizer, device):
    # Pré-aloca tensors para melhor performance
    batch_data = memory.sample(batch_size)

    # Separação mais eficiente dos dados do batch
    states = np.array([transition[0] for transition in batch_data]).squeeze()
    rewards = torch.FloatTensor([transition[1] for transition in batch_data]).unsqueeze(-1).to(device)
    actions = torch.LongTensor([transition[2] for transition in batch_data]).unsqueeze(-1).to(device)
    next_states = np.array([transition[3] for transition in batch_data]).squeeze()
    dones = torch.FloatTensor([transition[4] for transition in batch_data]).unsqueeze(-1).to(device)

    # Forward pass otimizado
    current_q_values = q(states).gather(1, actions)

    with torch.no_grad():
        # Double DQN: usar rede principal para seleção de ação
        next_actions = q(next_states).max(1)[1].unsqueeze(-1)
        next_q_values = q_target(next_states).gather(1, next_actions)
        target_q_values = rewards + gamma * next_q_values * dones

    # Calculando loss
    loss = F.smooth_l1_loss(current_q_values, target_q_values)

    # Backpropagation otimizada
    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping para estabilidade
    torch.nn.utils.clip_grad_norm_(q.parameters(), max_norm=10.0)
    optimizer.step()

    return loss.item()


def copy_weights(q, q_target):
    q_target.load_state_dict(q.state_dict())


def main(env, q, q_target, optimizer, device):
    t = 0
    gamma = 0.99
    batch_size = 64
    N = 100000
    eps = 0.01
    memory = replay_memory(N)
    update_interval = 50
    print_interval = 1

    score_lst = []
    total_score = 0.0
    loss_accumulator = 0.0
    loss_count = 0
    start_time = time.perf_counter()
    tempo_fase = time.perf_counter()

    #Diretorio para o TensorBoard
    writer = SummaryWriter(f'runs/Sonic-DuelDQN{int(time.time())}')

    # Pré-computa algumas variáveis
    action_space_n = env.action_space.n
    min_memory_size = 2000
    fase = 0

    # Loop de Episódios
    for k in range(2000):
        s = arrange(env.reset())
        done = False
        episode_score = 0.0
        #Variável para capturar o último info
        last_info = {}
        tempo_fase = time.perf_counter()
        fase = 0
        stage = 0

        while not done:
            # Seleção de ação otimizada
            if eps > np.random.rand():
                a = random.randint(0, action_space_n - 1)
            else:
                with torch.no_grad():
                    q_values = q(s)
                    a = q_values.argmax().item()

            # Renderiza o ambiente
            # env.render()

            s_prime, r, done, info = env.step(a)
            last_info = info

            s_prime = arrange(s_prime)
            episode_score += r

            # Armazena transição de forma mais eficiente
            memory.push((s, float(r), int(a), s_prime, int(1 - done)))
            s = s_prime

            # Treinamento otimizado
            if len(memory) > min_memory_size:
                loss = train(q, q_target, memory, batch_size, gamma, optimizer, device)
                loss_accumulator += loss
                loss_count += 1
                t += 1

                # Atualiza a rede alvo
                if t % update_interval == 0:
                    copy_weights(q, q_target)
                    torch.save(q.state_dict(), "sonic_q2.pth")
                    torch.save(q_target.state_dict(), "sonic_q_target2.pth")

            if fase != last_info.get('act', 0):
                tempo_fase = time.perf_counter()
                fase = last_info.get('act', 0)
            elif (time.perf_counter() - tempo_fase) > 250:
                done = True
                print(f"Tempo limite excedido na fase{fase}")
                break

        total_score += episode_score


        # Logging
        if k % print_interval == 0:
            time_spent = time.perf_counter() - start_time
            avg_score = total_score / print_interval
            avg_loss = loss_accumulator / max(loss_count, 1)

            stage = last_info.get('act', 0)

            print(
                f"{device} | Epoch: {k} | Score: {avg_score:.2f} | "
                f"Loss: {avg_loss:.4f} | Time: {time_spent:.2f}|"
                f"Stage: {stage:}"
            )

            # Tensorboard logging
            writer.add_scalar('Métricas/Score', total_score, k)
            writer.add_scalar('Métricas/Average_Loss', avg_loss, k)
            writer.add_scalar('Parâmetros/Epsilon', eps, k)
            writer.add_scalar('Métricas/Stage', stage, k)
            writer.add_scalar('Métricas/Tempo', time_spent, k)
            writer.add_scalar('Métricas/Tempo Estimado', time_spent * 1.09, k)

            score_lst.append(avg_score)

            # Reset contadores
            total_score = 0.0
            loss_accumulator = 0.0
            loss_count = 0
            start_time = time.perf_counter()
            # Salva scores de forma assíncrona
            pickle.dump(score_lst, open("score2.p", "wb"))

    # Cleanup
    writer.close()
    env.close()



if __name__ == "__main__":
    n_frame = 4
    # Criando o ambiente, definindo o jogo e a fase
    env = retro.make(game='SonicTheHedgehog-Genesis', state='GreenHillZone.Act1')
    env = wrap_sonic(env)  # Usando a nova função wrap_sonic

    # Configuração otimizada de device
    if torch.cuda.is_available():
        device = 'cuda'
        torch.backends.cudnn.benchmark = True  # Otimização para CNNs
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    print(f"Treinando no dispositivo: {device}")

    # Inicialização de modelos
    q = model(n_frame, env.action_space.n, device).to(device)
    q_target = model(n_frame, env.action_space.n, device).to(device)

    # Copia pesos iniciais para target network
    copy_weights(q, q_target)

    # Otimizador com configurações otimizadas
    optimizer = optim.Adam(q.parameters(), lr=0.0001)

    try:
        main(env, q, q_target, optimizer, device)
    except KeyboardInterrupt:
        print("\nTreinamento interrompido pelo usuário")
        # Salva estado atual
        torch.save(q.state_dict(), "sonic_q_interrupted2.pth")
        torch.save(q_target.state_dict(), "sonic_q_target_interrupted2.pth")
    finally:
        env.close()