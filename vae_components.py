"""Assignment 4A, Questions 1–4. Import these components for Q5."""
import argparse
from pathlib import Path
#import torch.nn as nn


import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Independent


class Encoder(nn.Module):

    #Constructor method for the Encoder class. It initializes the encoder network with a specified latent dimension.
    def __init__(self, latent): 
        
        super().__init__()
        # container module that sequentially applies a list of child modules to the input.
        # Each child module is added to the container in the order they are passed in the constructor.
        self.net = nn.Sequential(nn.Flatten(), 
                                 nn.Linear(784, 256),
                                 nn.ReLU(), 
                                 nn.Linear(256, 2 * latent))

   
    def forward(self, images):
        params = self.net(images)
        # Split the result into mu and var components of the latent Gaussian distribution
        mu, log_var = params.chunk(2, dim=-1)
        return mu, log_var

# Bernoulli : 1 logit per píxel
#Categorical : 256 logits per pixel (one for each possible value of the pixel)

class Decoder(nn.Module):
    #Maps the given latent codes onto the image space.

    def __init__(self, latent, likelihood):
        super().__init__()

        if likelihood not in ("bernoulli", "categorical"):
            raise ValueError("Choose bernoulli or categorical.")

        self.likelihood = likelihood
        self.dec1 = nn.Linear(latent, 256) #first layer of the decoder network, which maps the latent space to a hidden representation of size 256.
        # The second layer of the decoder network, which maps the hidden representation to the output image space.
        # The number of output values per pixel depends on the likelihood type (1 for Bernoulli, 256 for Categorical).
        values_per_pixel = 256 if likelihood == "categorical" else 1
        self.dec2 = nn.Linear(256, 784 * values_per_pixel)

    def forward(self, z):
        hidden = torch.relu(self.dec1(z))
        logits = self.dec2(hidden)

        if self.likelihood == "categorical":
            pixels = Categorical(logits=logits.reshape(-1, 28, 28, 256))
        else:
            pixels = Bernoulli(logits=logits.reshape(-1, 28, 28))

        return Independent(pixels, 2)

# -------------------------- Q3 ---------------------------
"""
Mathematically described in the report. Reparameterization trick to sample from N(mu, var) to N(0,1).
    :param mu: (Tensor) Mean of the latent Gaussian [B x D]
    :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
    :return: (Tensor) [B x D]
"""
# -------------------------- Q4 ---------------------------

#logvar is the log of the variance, so you will need to exponentiate it to get the standard deviation.
#torch.randn_like : generates a tensor with the same shape as the input tensor, filled with random values sampled from a normal distribution (mean = 0, variance = 1)

def sample(mu, logvar):  #this is a reparameterization trick, we sample from a standard normal distribution and then scale and shift it using the mean and standard deviation of the target distribution.
    
    #Draw one latent vector per image. All tensors have shape [B, D].
    
    std = torch.exp(0.5 * logvar)
    noise = torch.randn_like(mu)
    return mu + std * noise

# The function kl takes the same two arguments and returns the batch of kl divergences to 
#the standard normal distribution. Include the code in your report.  
# Kullback–Leibler (KL) divergence
# Regularization term that measures how much the learned distribution (parameterized by mu and logvar) 
# diverges from a standard normal distribution.
def kl(mu, logvar):

    variance = torch.exp(logvar)
    terms = mu.square() + variance - 1 - logvar

    return 0.5 * terms.sum(dim=-1)



#This function, download the images without training the model. 
# It will be useful to visualize the latent space before training.

@torch.no_grad() # disable gradient computation.

#Q1: draw latent vectors and then draw pixels from each decoder."""

def save_untrained_samples():
    from torchvision.utils import save_image

    folder = Path("samples")
    folder.mkdir(exist_ok=True)

    torch.manual_seed(42)
    latent = 16
    z = torch.randn(32, latent)

    for likelihood in ("bernoulli", "categorical"):
        decoder = Decoder(latent, likelihood)
        images = decoder(z).sample().float()

        if likelihood == "categorical":
            images = images / 255.0

        save_image(
            images.unsqueeze(1),
            folder / f"{likelihood}_untrained.png",
            nrow=8,
        )


if __name__ == "__main__":
    save_untrained_samples()