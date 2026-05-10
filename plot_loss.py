import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

log_path = '/tmp/nanogpt_train.log'

train_iters, train_losses = [], []
val_iters, val_train_losses, val_losses = [], [], []

with open(log_path) as f:
    for line in f:
        # per-iter training loss
        m = re.match(r'iter (\d+): loss ([0-9.]+)', line)
        if m:
            train_iters.append(int(m.group(1)))
            train_losses.append(float(m.group(2)))
        # eval checkpoints (train + val)
        m = re.match(r'step (\d+): train loss ([0-9.]+), val loss ([0-9.]+)', line)
        if m:
            val_iters.append(int(m.group(1)))
            val_train_losses.append(float(m.group(2)))
            val_losses.append(float(m.group(3)))

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(train_iters, train_losses, color='steelblue', alpha=0.4, linewidth=0.8, label='Train loss (per iter)')
ax.plot(val_iters, val_train_losses, 'o-', color='steelblue', linewidth=2, markersize=5, label='Train loss (eval)')
ax.plot(val_iters, val_losses, 's-', color='tomato', linewidth=2, markersize=5, label='Val loss (eval)')

# annotate final values
ax.annotate(f'{val_train_losses[-1]:.3f}', xy=(val_iters[-1], val_train_losses[-1]),
            xytext=(8, 4), textcoords='offset points', color='steelblue', fontsize=9)
ax.annotate(f'{val_losses[-1]:.3f}', xy=(val_iters[-1], val_losses[-1]),
            xytext=(8, -12), textcoords='offset points', color='tomato', fontsize=9)

ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Cross-entropy loss', fontsize=12)
ax.set_title('nanoGPT — Shakespeare char training (0.8M params, CPU)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_xlim(left=0)

plt.tight_layout()
plt.savefig('/home/user/nanoGPT/loss_curve.png', dpi=150)
print("Saved loss_curve.png")
