#!/usr/bin/env python
"""
Quick Test Script for SD1.5 MoE and Dense Training

Tests:
1. Model loading and MoE application
2. Forward pass with dummy data
3. Mini training loop (few steps)
4. Checkpoint save/load
5. Inference check

Usage:
    # Quick test (single GPU)
    python test_sd15_training.py --test_mode quick
    
    # Full test with real dataset (limited samples)
    python test_sd15_training.py --test_mode full \
        --dataset_path /scratch/khasti/datasets/instructpix2pix
    
    # Test inference from checkpoint
    python test_sd15_training.py --test_mode inference \
        --checkpoint /path/to/checkpoint.pt \
        --input_image test.jpg
"""

import argparse
import os
import sys
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

# Import MoE components
from train_sd15_moe_pix2pix import (
    MoEFeedForward,
    apply_moe_to_unet,
    get_moe_aux_loss,
    InstructPix2PixDataset,
)


def print_header(msg):
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60)


def test_moe_application():
    """Test MoE application to UNet."""
    print_header("Test 1: MoE Application to UNet")
    
    print("Loading UNet...")
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="unet"
    )
    
    # Count original FFN blocks
    original_params = sum(p.numel() for p in unet.parameters())
    print(f"Original UNet params: {original_params:,}")
    
    # Apply MoE
    print("Applying MoE (4 experts, top-2)...")
    num_replaced = apply_moe_to_unet(unet, num_experts=4)
    print(f"Replaced {num_replaced} FFN blocks with MoE")
    
    # Count new params
    new_params = sum(p.numel() for p in unet.parameters())
    print(f"MoE UNet params: {new_params:,}")
    print(f"Param increase: {(new_params - original_params):,} ({100*(new_params/original_params - 1):.1f}%)")
    
    # Verify MoE modules exist
    moe_count = sum(1 for m in unet.modules() if isinstance(m, MoEFeedForward))
    print(f"MoEFeedForward modules in UNet: {moe_count}")
    
    assert num_replaced > 0, "No FFN blocks were replaced!"
    assert moe_count == num_replaced, "MoE count mismatch!"
    
    print("✓ MoE application test passed!")
    return unet


def test_forward_pass(unet, device="cuda"):
    """Test forward pass with dummy data."""
    print_header("Test 2: Forward Pass")
    
    unet = unet.to(device)
    unet.eval()
    
    batch_size = 2
    
    # Dummy inputs (8 channels for InstructPix2Pix)
    latent_input = torch.randn(batch_size, 8, 32, 32).to(device)
    timesteps = torch.randint(0, 1000, (batch_size,)).to(device)
    encoder_hidden_states = torch.randn(batch_size, 77, 768).to(device)
    
    print(f"Input shape: {latent_input.shape}")
    print(f"Timesteps: {timesteps}")
    print(f"Encoder hidden states: {encoder_hidden_states.shape}")
    
    # Modify conv_in for 8 channels
    if unet.conv_in.in_channels != 8:
        print("Converting UNet to 8 input channels...")
        in_channels = 8
        out_channels = unet.conv_in.out_channels
        with torch.no_grad():
            new_conv_in = nn.Conv2d(
                in_channels, out_channels,
                kernel_size=unet.conv_in.kernel_size,
                padding=unet.conv_in.padding,
            ).to(device)
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            new_conv_in.bias.copy_(unet.conv_in.bias)
            unet.conv_in = new_conv_in
    
    # Forward pass
    with torch.no_grad():
        output = unet(latent_input, timesteps, encoder_hidden_states)
    
    print(f"Output shape: {output.sample.shape}")
    
    # Check MoE auxiliary loss
    aux_loss = get_moe_aux_loss(unet)
    print(f"MoE auxiliary loss: {aux_loss.item():.4f}")
    
    assert output.sample.shape == (batch_size, 4, 32, 32), "Output shape mismatch!"
    
    print("✓ Forward pass test passed!")
    return True


def test_training_step(unet, device="cuda"):
    """Test a single training step."""
    print_header("Test 3: Training Step")
    
    unet = unet.to(device)
    unet.train()
    
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-5)
    
    batch_size = 2
    latent_input = torch.randn(batch_size, 8, 32, 32).to(device)
    timesteps = torch.randint(0, 1000, (batch_size,)).to(device)
    encoder_hidden_states = torch.randn(batch_size, 77, 768).to(device)
    target_noise = torch.randn(batch_size, 4, 32, 32).to(device)
    
    print("Running training step...")
    
    optimizer.zero_grad()
    output = unet(latent_input, timesteps, encoder_hidden_states)
    
    main_loss = F.mse_loss(output.sample, target_noise)
    aux_loss = get_moe_aux_loss(unet)
    total_loss = main_loss + 0.01 * aux_loss
    
    print(f"Main loss: {main_loss.item():.4f}")
    print(f"Aux loss: {aux_loss.item():.4f}")
    print(f"Total loss: {total_loss.item():.4f}")
    
    total_loss.backward()
    
    # Check gradients exist
    grad_count = sum(1 for p in unet.parameters() if p.grad is not None)
    total_params = sum(1 for p in unet.parameters())
    print(f"Parameters with gradients: {grad_count}/{total_params}")
    
    optimizer.step()
    
    print("✓ Training step test passed!")
    return True


def test_checkpoint_save_load(unet, device="cuda"):
    """Test checkpoint save and load."""
    print_header("Test 4: Checkpoint Save/Load")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = os.path.join(tmpdir, "test_checkpoint.pt")
        
        # Save
        print(f"Saving checkpoint to {checkpoint_path}...")
        torch.save({
            'epoch': 0,
            'global_step': 100,
            'best_loss': 0.5,
            'unet_state_dict': unet.state_dict(),
            'model_type': 'moe',
        }, checkpoint_path)
        
        # Load
        print("Loading checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Global step: {checkpoint['global_step']}")
        print(f"Best loss: {checkpoint['best_loss']}")
        print(f"Model type: {checkpoint.get('model_type', 'unknown')}")
        
        # Verify state dict
        state_dict = checkpoint['unet_state_dict']
        print(f"State dict keys: {len(state_dict)}")
        
        # Check MoE keys exist
        moe_keys = [k for k in state_dict.keys() if 'moe' in k.lower() or 'expert' in k.lower()]
        print(f"MoE-related keys: {len(moe_keys)}")
        
    print("✓ Checkpoint save/load test passed!")
    return True


def test_mini_training(dataset_path, device="cuda", num_samples=10, num_steps=5):
    """Test mini training loop with real dataset."""
    print_header("Test 5: Mini Training Loop")
    
    print(f"Loading models...")
    
    tokenizer = CLIPTokenizer.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="tokenizer"
    )
    text_encoder = CLIPTextModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="text_encoder"
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="vae"
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="unet"
    )
    noise_scheduler = DDPMScheduler.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="scheduler"
    )
    
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    
    # Convert to InstructPix2Pix
    print("Converting UNet for InstructPix2Pix...")
    in_channels = 8
    out_channels = unet.conv_in.out_channels
    with torch.no_grad():
        new_conv_in = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=unet.conv_in.kernel_size,
            padding=unet.conv_in.padding,
        )
        new_conv_in.weight.zero_()
        new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
        new_conv_in.bias.copy_(unet.conv_in.bias)
        unet.conv_in = new_conv_in
    
    # Apply MoE
    print("Applying MoE...")
    num_replaced = apply_moe_to_unet(unet, num_experts=4)
    print(f"Replaced {num_replaced} FFN blocks")
    
    unet = unet.to(device)
    
    # Load dataset
    print(f"Loading dataset from {dataset_path}...")
    dataset = InstructPix2PixDataset(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        resolution=256,
        max_samples=num_samples,
    )
    print(f"Dataset size: {len(dataset)} samples")
    
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=2, shuffle=True, num_workers=0
    )
    
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-5)
    
    print(f"\nRunning {num_steps} training steps...")
    unet.train()
    
    for step, batch in enumerate(dataloader):
        if step >= num_steps:
            break
        
        original_images = batch['original_image'].to(device)
        edited_images = batch['edited_image'].to(device)
        input_ids = batch['input_ids'].to(device)
        
        with torch.no_grad():
            original_latents = vae.encode(original_images).latent_dist.sample() * 0.18215
            edited_latents = vae.encode(edited_images).latent_dist.sample() * 0.18215
            encoder_hidden_states = text_encoder(input_ids)[0]
        
        noise = torch.randn_like(edited_latents)
        timesteps = torch.randint(0, 1000, (edited_latents.shape[0],), device=device).long()
        noisy_latents = noise_scheduler.add_noise(edited_latents, noise, timesteps)
        latent_input = torch.cat([noisy_latents, original_latents], dim=1)
        
        optimizer.zero_grad()
        noise_pred = unet(latent_input, timesteps, encoder_hidden_states).sample
        main_loss = F.mse_loss(noise_pred, noise)
        aux_loss = get_moe_aux_loss(unet)
        loss = main_loss + 0.01 * aux_loss
        
        loss.backward()
        optimizer.step()
        
        print(f"  Step {step+1}: loss={loss.item():.4f} (main={main_loss.item():.4f}, aux={aux_loss.item():.4f})")
    
    print("✓ Mini training loop test passed!")
    return True


def test_inference(checkpoint_path, input_image_path=None, device="cuda"):
    """Test inference from checkpoint."""
    print_header("Test 6: Inference Check")
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    model_type = checkpoint.get('model_type', 'moe')  # Default to MoE
    print(f"Model type: {model_type}")
    
    # Load base UNet
    print("Loading base UNet...")
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="unet"
    )
    
    # Convert to InstructPix2Pix
    in_channels = 8
    out_channels = unet.conv_in.out_channels
    with torch.no_grad():
        new_conv_in = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=unet.conv_in.kernel_size,
            padding=unet.conv_in.padding,
        )
        new_conv_in.weight.zero_()
        new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
        new_conv_in.bias.copy_(unet.conv_in.bias)
        unet.conv_in = new_conv_in
    
    # Apply MoE if needed
    if model_type == 'moe':
        print("Applying MoE transformation...")
        num_replaced = apply_moe_to_unet(unet, num_experts=4)
        print(f"Replaced {num_replaced} FFN blocks")
    
    # Load weights
    print("Loading trained weights...")
    unet.load_state_dict(checkpoint['unet_state_dict'])
    unet = unet.to(device)
    unet.eval()
    
    # Quick inference test with dummy data
    print("Running inference with dummy data...")
    with torch.no_grad():
        latent_input = torch.randn(1, 8, 32, 32).to(device)
        timesteps = torch.tensor([500]).to(device)
        encoder_hidden_states = torch.randn(1, 77, 768).to(device)
        
        output = unet(latent_input, timesteps, encoder_hidden_states)
        print(f"Output shape: {output.sample.shape}")
    
    # If input image provided, do real inference
    if input_image_path and os.path.exists(input_image_path):
        print(f"\nRunning inference on {input_image_path}...")
        # This would need full pipeline - just verify it loads
        print("(Full inference requires complete pipeline setup)")
    
    print(f"\nCheckpoint info:")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Global step: {checkpoint.get('global_step', 'N/A')}")
    print(f"  Best loss: {checkpoint.get('best_loss', 'N/A')}")
    
    print("✓ Inference check passed!")
    return True


def run_quick_test(device="cuda"):
    """Run quick test without real dataset."""
    print_header("QUICK TEST MODE")
    print("Testing MoE model components without real dataset")
    
    unet = test_moe_application()
    test_forward_pass(unet, device)
    test_training_step(unet, device)
    test_checkpoint_save_load(unet, device)
    
    print("\n" + "=" * 60)
    print("ALL QUICK TESTS PASSED! ✓")
    print("=" * 60)


def run_full_test(dataset_path, device="cuda"):
    """Run full test with real dataset."""
    print_header("FULL TEST MODE")
    print(f"Testing with dataset: {dataset_path}")
    
    unet = test_moe_application()
    test_forward_pass(unet, device)
    test_training_step(unet, device)
    test_checkpoint_save_load(unet, device)
    
    # Clean up and run mini training
    del unet
    torch.cuda.empty_cache()
    
    test_mini_training(dataset_path, device, num_samples=10, num_steps=5)
    
    print("\n" + "=" * 60)
    print("ALL FULL TESTS PASSED! ✓")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, default='quick',
                        choices=['quick', 'full', 'inference'],
                        help='Test mode: quick (no dataset), full (with dataset), inference')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Path to InstructPix2Pix dataset (for full test)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path (for inference test)')
    parser.add_argument('--input_image', type=str, default=None,
                        help='Input image path (for inference test)')
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    if args.test_mode == 'quick':
        run_quick_test(device)
    
    elif args.test_mode == 'full':
        if not args.dataset_path:
            print("ERROR: --dataset_path required for full test")
            sys.exit(1)
        run_full_test(args.dataset_path, device)
    
    elif args.test_mode == 'inference':
        if not args.checkpoint:
            print("ERROR: --checkpoint required for inference test")
            sys.exit(1)
        test_inference(args.checkpoint, args.input_image, device)


if __name__ == '__main__':
    main()
