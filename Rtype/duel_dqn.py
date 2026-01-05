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
from wrappers import wrap_rtype

# Pré processamento
def arrange(s):
    if isinstance(s, torch.Tensor):
        return s
    return np.expand_dims(np.transpose(np.array(s), (2, 0, 1)), 0)

# Buffer de experiênciass
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(args)

    def sample(self, batch_size):
        indices = np.random.choice(len(self.memory), batch_size, replace=False)
        return [self.memory[i] for i in indices]

    def __len__(self):
        return len(self.memory)

# Rede Neural
class DuelDQN(nn.Module):
    def __init__(self, n_frame, n_action, device):
        super().__init__()
        #Camadas Convolucionais
        self.conv1 = nn.Conv2d(n_frame, 32, 8, 4, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, 1, padding=1)

        with torch.no_grad():
            conv_out = self._forward_conv(torch.zeros(1, n_frame, 84, 84))
            self.conv_out_size = conv_out.view(-1).shape[0]

        self.fc = nn.Linear(self.conv_out_size, 512)
        self.advantage = nn.Linear(512, n_action)
        self.value = nn.Linear(512, 1)
        self.device = device

        # Inicialização dos pesos para estabilidade
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def _forward_conv(self, x):
        return F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x).to(self.device)

        x = self._forward_conv(x)
        x = F.relu(self.fc(x.view(x.size(0), -1)))
        adv, val = self.advantage(x), self.value(x)
        return val + adv - adv.mean(dim=1, keepdim=True)


def main():
    #otimizações
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    #Detecção de hardware
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_mixed_precision = device == 'cuda' and torch.cuda.get_device_capability()[0] >= 7
    scaler = torch.amp.GradScaler('cuda') if use_mixed_precision else None

    print(f"Device: {device}" + (" + Mixed Precision" if use_mixed_precision else ""))

    #Diretorio do Tensorboard
    writer = SummaryWriter(f'runs/RType-DuelDQN_{int(time.time())}')

    # Hiperparametros
    n_frame, batch_size, memory_size = 4, 128, 100000  # Batch
    gamma, lr = 0.99, 0.0005  # LR
    eps_start, eps_end, eps_decay_steps = 1.0, 0.01, 6000  # Decay
    update_freq, save_freq = 100, 100  # Target net update
    min_memory_size, train_freq, max_steps = 10000, 4, 10000


    reward_clip = 5.0
    loss_clip = 50.0

    #Inicializar Ambiente
    env = wrap_rtype(retro.make('RType-Sms'))
    n_action = env.action_space.n

    #Rede principal e alvo
    q_net = DuelDQN(n_frame, n_action, device).to(device)
    target_net = DuelDQN(n_frame, n_action, device).to(device)
    target_net.load_state_dict(q_net.state_dict())

    # Otimizador adam
    optimizer = optim.Adam(q_net.parameters(), lr=lr, eps=1e-8)  # Epsilon padrão
    memory = ReplayMemory(memory_size)

    step_count, loss_count = 0, 0
    recent_scores = deque(maxlen=100)
    recent_losses = deque(maxlen=1000)  # Mais amostras para média mais estável
    start_time = time.time()

    #Loop de episódios
    for episode in range(5000):
        state = arrange(env.reset())
        episode_score, steps = 0, 0
        episode_losses = []

        if episode == 0:
            writer.add_graph(q_net, torch.FloatTensor(state).to(device))

        while steps < max_steps:
            # Epsilon decay linear
            eps = max(eps_end, eps_start - (eps_start - eps_end) * step_count / eps_decay_steps)

            # Escolher ação
            if random.random() < eps:
                action = random.randint(0, n_action - 1)
            else:
                with torch.no_grad():
                    if use_mixed_precision:
                        with torch.amp.autocast('cuda'):
                            action = q_net(state).argmax().item()
                    else:
                        action = q_net(state).argmax().item()

            next_state, reward, done, info = env.step(action)
            next_state = arrange(next_state)

            # Reward clipping
            reward = np.clip(reward, -reward_clip, reward_clip)

            episode_score += reward
            steps += 1
            step_count += 1

            memory.push(state, action, reward, next_state, 1 - done)
            state = next_state

            # Treinamento da rede
            if len(memory) > min_memory_size and step_count % train_freq == 0:
                batch = memory.sample(batch_size)

                states = torch.FloatTensor(np.array([item[0] for item in batch]).squeeze()).to(device,
                                                                                               non_blocking=True)
                actions = torch.LongTensor([item[1] for item in batch]).to(device, non_blocking=True)
                rewards = torch.FloatTensor([item[2] for item in batch]).to(device, non_blocking=True)
                next_states = torch.FloatTensor(np.array([item[3] for item in batch]).squeeze()).to(device,
                                                                                                    non_blocking=True)
                dones = torch.FloatTensor([item[4] for item in batch]).to(device, non_blocking=True)

                #Treinamento com mixed precisions
                if scaler:
                    with torch.amp.autocast('cuda'):
                        current_q = q_net(states).gather(1, actions.unsqueeze(1)).squeeze()
                        with torch.no_grad():
                            # Double DQN para reduzir overestimation
                            next_actions = q_net(next_states).argmax(dim=1)
                            next_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
                            target_q = rewards + gamma * next_q * dones
                            # Clamp
                            target_q = torch.clamp(target_q, -loss_clip, loss_clip)

                        # MSE loss para aprendizado mais agressivo
                        loss = F.mse_loss(current_q, target_q)

                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)  # Grad clipping
                    scaler.step(optimizer)
                    scaler.update()
                # Treinamento sem mixed precisions
                else:
                    current_q = q_net(states).gather(1, actions.unsqueeze(1)).squeeze()
                    with torch.no_grad():
                        # Double DQN
                        next_actions = q_net(next_states).argmax(dim=1)
                        next_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
                        target_q = rewards + gamma * next_q * dones
                        # Clamp
                        target_q = torch.clamp(target_q, -loss_clip, loss_clip)

                    # MSE loss
                    loss = F.mse_loss(current_q, target_q)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
                    optimizer.step()

                loss_count += 1
                loss_val = loss.item()
                episode_losses.append(loss_val)
                recent_losses.append(loss_val)

                if step_count % update_freq == 0:
                    target_net.load_state_dict(q_net.state_dict())

            if done:
                break

        recent_scores.append(episode_score)

        # Logging
        episode_time = time.time() - start_time
        eps_current = max(eps_end, eps_start - (eps_start - eps_end) * step_count / eps_decay_steps)

        writer.add_scalar('Episode/Score', episode_score, episode)
        writer.add_scalar('Episode/Epsilon', eps_current, episode)
        writer.add_scalar('Episode/Steps', steps, episode)
        writer.add_scalar('Episode/Time', episode_time, episode)
        writer.add_scalar('Episode/Estimated Time', episode_time*4, episode)

        if episode_losses:
            avg_episode_loss = np.mean(episode_losses)
            writer.add_scalar('Episode/Avg_Loss', avg_episode_loss, episode)

        if episode % 10 == 0:
            avg_score = np.mean(list(recent_scores)[-10:]) if len(recent_scores) >= 10 else episode_score
            avg_loss = np.mean(list(recent_losses)[-100:]) if len(recent_losses) >= 100 else 0.0

            print(f"Ep {episode:4d} | Score: {avg_score:6.1f} | Eps: {eps_current:.3f} | "
                  f"Loss: {avg_loss:.4f} | Steps: {steps:4d} | Time: {episode_time:.1f}s")

            writer.flush()

            if episode > 0 and episode % save_freq == 0:
                torch.save({
                    'model_state_dict': q_net.state_dict(),
                    'target_state_dict': target_net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'episode': episode,
                    'eps': eps_current,
                    'scores': list(recent_scores),
                    'losses': list(recent_losses)[-100:],  # Salvar últimas 100 losses
                    'step_count': step_count
                }, f"rtype_5.pth")

        start_time = time.time()

    writer.close()
    env.close()
    torch.save({
        'model_state_dict': q_net.state_dict(),
        'final_episode': 5000,
        'final_scores': list(recent_scores)
    }, "rtype_final5.pth")


if __name__ == "__main__":
    main()