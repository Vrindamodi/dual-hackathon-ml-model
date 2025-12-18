#!/usr/bin/env python3
"""
Simplified Model Evaluation Script
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from simple_train import SimpleSegmentationDataset, SimpleUNet, calculate_iou, CombinedLoss

def evaluate_model():
    """Evaluate the trained model"""
    print("Loading trained model...")
    
    # Load the trained model
    try:
        checkpoint = torch.load('models/enhanced_model.pth', map_location='cpu')
        print("Loaded enhanced model")
    except:
        checkpoint = torch.load('models/simple_model.pth', map_location='cpu')
        print("Loaded simple model")
    config = checkpoint['config']
    
    # Initialize model
    model = SimpleUNet(num_classes=config['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create test dataset
    test_dataset = SimpleSegmentationDataset(
        num_samples=20, 
        image_size=config['image_size'], 
        num_classes=config['num_classes']
    )
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    print(f"Evaluating on {len(test_dataset)} test samples...")
    
    # Evaluation metrics
    total_iou = 0.0
    total_samples = 0
    
    # Store some predictions for visualization
    sample_images = []
    sample_masks = []
    sample_predictions = []
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(test_loader):
            # Forward pass
            outputs = model(images)
            
            # Get predicted classes
            pred_classes = torch.argmax(outputs, dim=1)
            
            # Calculate IoU for each sample in batch
            for i in range(images.shape[0]):
                sample_iou = calculate_iou(
                    pred_classes[i], 
                    masks[i], 
                    config['num_classes']
                )
                total_iou += sample_iou.item()
                total_samples += 1
                
                # Store first few samples for visualization
                if len(sample_images) < 5:
                    sample_images.append(images[i])
                    sample_masks.append(masks[i])
                    sample_predictions.append(pred_classes[i])
    
    # Calculate average IoU
    avg_iou = total_iou / total_samples
    
    print(f"\nEvaluation Results:")
    print(f"Average IoU: {avg_iou:.4f}")
    print(f"Total samples evaluated: {total_samples}")
    
    # Visualize sample predictions
    visualize_results(sample_images, sample_masks, sample_predictions, config)
    
    # Create performance report
    create_performance_report(checkpoint, avg_iou, total_samples)
    
    return avg_iou

def visualize_results(images, masks, predictions, config):
    """Visualize sample predictions"""
    print("Creating visualization...")
    
    fig, axes = plt.subplots(len(images), 3, figsize=(15, 5*len(images)))
    if len(images) == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(len(images)):
        # Original image (denormalize)
        img = images[i].permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Ground truth mask
        mask = masks[i].numpy()
        
        # Predicted mask
        pred = predictions[i].numpy()
        
        # Plot
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Original Image {i+1}')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask, cmap='tab20')
        axes[i, 1].set_title(f'Ground Truth {i+1}')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred, cmap='tab20')
        axes[i, 2].set_title(f'Prediction {i+1}')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/sample_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved to results/sample_predictions.png")

def create_performance_report(checkpoint, avg_iou, total_samples):
    """Create performance report"""
    print("Generating performance report...")
    
    # Extract training history
    train_losses = checkpoint['train_losses']
    val_losses = checkpoint['val_losses']
    train_ious = checkpoint['train_ious']
    val_ious = checkpoint['val_ious']
    
    # Create comprehensive report
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training loss curves
    axes[0, 0].plot(train_losses, label='Train Loss', color='blue')
    axes[0, 0].plot(val_losses, label='Validation Loss', color='red')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Training IoU curves
    axes[0, 1].plot(train_ious, label='Train IoU', color='blue')
    axes[0, 1].plot(val_ious, label='Validation IoU', color='red')
    axes[0, 1].set_title('Training and Validation IoU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Final performance metrics
    metrics = ['Final Train IoU', 'Final Val IoU', 'Test IoU']
    values = [train_ious[-1], val_ious[-1], avg_iou]
    colors = ['blue', 'red', 'green']
    
    bars = axes[1, 0].bar(metrics, values, color=colors)
    axes[1, 0].set_title('Performance Metrics')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].set_ylim(0, max(values) * 1.2)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                       f'{value:.4f}', ha='center', va='bottom')
    
    # Model information
    config = checkpoint['config']
    info_text = f"""
    Model Architecture: SimpleUNet
    Number of Classes: {config['num_classes']}
    Image Size: {config['image_size']}
    Batch Size: {config['batch_size']}
    Learning Rate: {config['learning_rate']}
    Training Epochs: {config['epochs']}
    Device: {config['device']}
    
    Test Samples: {total_samples}
    """
    
    axes[1, 1].text(0.1, 0.5, info_text, transform=axes[1, 1].transAxes,
                   fontsize=12, verticalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1, 1].set_title('Model Configuration')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/performance_report.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Performance report saved to results/performance_report.png")

if __name__ == "__main__":
    # Ensure results directory exists
    import os
    os.makedirs('results', exist_ok=True)
    
    # Run evaluation
    avg_iou = evaluate_model()
    
    print(f"\nFinal Evaluation Complete!")
    print(f"Test Set Average IoU: {avg_iou:.4f}")
