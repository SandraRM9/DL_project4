# Question 6 implement a training loop and ELBO loss

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import vae_components as vae_c

# load mnist data, split into train and val
def loaders(batch_size=128):
    transform = transforms.ToTensor()
    full_train = datasets.MNIST("data", train=True, download=True, transform=transform)
    test = datasets.MNIST("data", train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(42)
    train, val = random_split(full_train, [55000, 5000], generator=generator)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size)
    test_loader = DataLoader(test, batch_size=batch_size)

    return train_loader, val_loader, test_loader

# bernoulli (pixels 0 or 1) or categorical (0-255)
def targets(x, output):
    x = x.squeeze(1)
    if output == "categorical":
        return (x * 255).round().long() 
    return (x > 0.5).float()

# ELBO loss
def elbo_loss(vae, x, output):
    mu, logvar = vae.encoder(x)
    # reparametrization trick q4
    z = vae_c.sample(mu, logvar)
    distribution = vae.decoder(z)

    reconstruction = distribution.log_prob(targets(x, output))
    kl = vae_c.kl(mu, logvar)
    reconstruction_loss = -reconstruction
    loss = (reconstruction_loss + kl).mean()
    return loss, reconstruction_loss.mean(), kl.mean()

# pass over data, returns avg loss, reconstruction term and kl term per image
def epoch(vae, loader, output, optimizer=None):
    training = optimizer is not None
    vae.train(training)

    total_loss, total_rec, total_kl, n = 0.0, 0.0, 0.0, 0

    with torch.set_grad_enabled(training):
        for x, _ in loader: 
            loss, reconstruction, kl = elbo_loss(vae, x, output)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch = x.size(0)
            total_loss += loss.item() * batch
            total_rec += reconstruction.item() * batch
            total_kl += kl.item() * batch
            n += batch 

    return total_loss / n, total_rec / n, total_kl / n

# training loop
def train(vae, train_loader, val_loader, output, epochs=10, lr=1e-3):
    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)
    history = {"train": [], "val": []}

    for epoch_number in range(1, epochs + 1):
        train_result = epoch(vae, train_loader, output, optimizer)
        val_result = epoch(vae, val_loader, output)

        history["train"].append(train_result)
        history["val"].append(val_result)

        print(f"epoch {epoch_number}: train loss: {train_result[0]:.2f}, val loss: {val_result[0]:.2f}")

    return history