/**
 * @file train_doodles.cpp
 * @brief Main training executable for Quick, Draw! doodle classifier
 * 
 * Trains a multi-layer perceptron on the Quick, Draw! dataset using
 * our custom CUDA neural network implementation.
 */

#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>

#include "cuda_crawl/kernels.cuh"
#include "cuda_crawl/nn/tensor.cuh"
#include "cuda_crawl/nn/network.cuh"
#include "cuda_crawl/nn/linear.cuh"
#include "cuda_crawl/nn/activation.cuh"
#include "cuda_crawl/nn/dropout.cuh"
#include "cuda_crawl/data/dataloader.cuh"

using namespace cuda_crawl;

// Training hyperparameters
constexpr int BATCH_SIZE = 128;
constexpr int NUM_EPOCHS = 20;
constexpr float INITIAL_LR = 0.01f;
constexpr float LR_DECAY = 0.95f;
constexpr float MOMENTUM = 0.9f;
constexpr float DROPOUT_RATE = 0.2f;

// Network architecture
constexpr int INPUT_SIZE = 784;    // 28x28 images
constexpr int HIDDEN1_SIZE = 512;
constexpr int HIDDEN2_SIZE = 256;
constexpr int HIDDEN3_SIZE = 128;
constexpr int NUM_CLASSES = 10;

// Category names for display
const char* CATEGORY_NAMES[NUM_CLASSES] = {
    "cat", "dog", "fish", "bird", "apple",
    "banana", "car", "bicycle", "house", "tree"
};

/**
 * @brief Build the neural network
 */
Network buildNetwork() {
    Network net;
    
    // Layer 1: Input -> Hidden1
    net.add<Linear>(INPUT_SIZE, HIDDEN1_SIZE, true, 12345);
    net.add<ReLU>();
    net.add<Dropout>(DROPOUT_RATE);
    
    // Layer 2: Hidden1 -> Hidden2
    net.add<Linear>(HIDDEN1_SIZE, HIDDEN2_SIZE, true, 23456);
    net.add<ReLU>();
    net.add<Dropout>(DROPOUT_RATE);
    
    // Layer 3: Hidden2 -> Hidden3
    net.add<Linear>(HIDDEN2_SIZE, HIDDEN3_SIZE, true, 34567);
    net.add<ReLU>();
    
    // Layer 4: Hidden3 -> Output
    net.add<Linear>(HIDDEN3_SIZE, NUM_CLASSES, true, 45678);
    net.add<Softmax>();
    
    return net;
}

/**
 * @brief Train for one epoch
 */
float trainEpoch(Network& net, DataLoader& loader, float lr, 
                 int& total_samples, float& total_loss) {
    net.setTraining(true);
    loader.reset();
    
    total_samples = 0;
    total_loss = 0.0f;
    int correct = 0;
    
    Tensor grad_output;
    
    while (loader.hasNext()) {
        Batch batch = loader.nextBatch();
        
        // Wrap batch data in tensor
        Tensor input({batch.size, INPUT_SIZE});
        input.setExternalData(batch.images);
        
        // Forward pass
        Tensor output = net.forward(input);
        
        // Compute loss
        float loss = net.computeLoss(output, batch.labels, batch.size, NUM_CLASSES);
        total_loss += loss * batch.size;
        
        // Compute accuracy
        float acc = net.computeAccuracy(output, batch.labels, batch.size, NUM_CLASSES);
        correct += static_cast<int>(acc * batch.size);
        
        // Compute loss gradient
        net.computeLossGradient(output, batch.labels, grad_output, 
                                batch.size, NUM_CLASSES);
        
        // Backward pass
        net.backward(grad_output);
        
        // Update weights
        net.updateWeights(lr, MOMENTUM);
        
        total_samples += batch.size;
        
        // Release external data
        input.setExternalData(nullptr);
    }
    
    return static_cast<float>(correct) / static_cast<float>(total_samples);
}

/**
 * @brief Evaluate on validation/test set
 */
float evaluate(Network& net, DataLoader& loader) {
    net.setTraining(false);
    loader.reset();
    
    int total_samples = 0;
    int correct = 0;
    
    while (loader.hasNext()) {
        Batch batch = loader.nextBatch();
        
        Tensor input({batch.size, INPUT_SIZE});
        input.setExternalData(batch.images);
        
        Tensor output = net.forward(input);
        
        float acc = net.computeAccuracy(output, batch.labels, batch.size, NUM_CLASSES);
        correct += static_cast<int>(acc * batch.size);
        total_samples += batch.size;
        
        input.setExternalData(nullptr);
    }
    
    return static_cast<float>(correct) / static_cast<float>(total_samples);
}

/**
 * @brief Print a progress bar
 */
void printProgress(int current, int total, float loss, float acc) {
    const int bar_width = 30;
    float progress = static_cast<float>(current) / static_cast<float>(total);
    int filled = static_cast<int>(progress * bar_width);
    
    std::cout << "\r  [";
    for (int i = 0; i < bar_width; i++) {
        if (i < filled) std::cout << "=";
        else if (i == filled) std::cout << ">";
        else std::cout << " ";
    }
    std::cout << "] " << std::setw(3) << static_cast<int>(progress * 100) << "% "
              << "loss: " << std::fixed << std::setprecision(4) << loss << " "
              << "acc: " << std::setprecision(2) << (acc * 100) << "%"
              << std::flush;
}

int main(int argc, char* argv[]) {
    std::cout << "============================================================\n";
    std::cout << "   Quick, Draw! Doodle Classifier - CUDA Neural Network\n";
    std::cout << "============================================================\n\n";
    
    // Check CUDA availability
    if (!checkCudaAvailable()) {
        std::cerr << "Error: No CUDA device available!\n";
        return 1;
    }
    
    // Print device info
    printDeviceInfo();
    std::cout << "\n";
    
    // Paths
    std::string data_dir = "data/quickdraw";
    std::string train_path = data_dir + "/train/data.bin";
    std::string val_path = data_dir + "/val/data.bin";
    std::string test_path = data_dir + "/test/data.bin";
    std::string model_path = "models/doodle_classifier.bin";
    
    // Allow custom data path from command line
    if (argc > 1) {
        data_dir = argv[1];
        train_path = data_dir + "/train/data.bin";
        val_path = data_dir + "/val/data.bin";
        test_path = data_dir + "/test/data.bin";
    }
    
    // Load data
    std::cout << "Loading datasets...\n";
    DataLoader train_loader(train_path, BATCH_SIZE, true);
    DataLoader val_loader(val_path, BATCH_SIZE, false);
    
    std::cout << "  Train: " << train_loader.numSamples() << " samples, "
              << train_loader.numBatches() << " batches\n";
    std::cout << "  Val:   " << val_loader.numSamples() << " samples, "
              << val_loader.numBatches() << " batches\n\n";
    
    // Build network
    std::cout << "Building network...\n";
    Network net = buildNetwork();
    net.summary();
    std::cout << "\n";
    
    // Training configuration
    std::cout << "Training configuration:\n";
    std::cout << "  Batch size:     " << BATCH_SIZE << "\n";
    std::cout << "  Epochs:         " << NUM_EPOCHS << "\n";
    std::cout << "  Initial LR:     " << INITIAL_LR << "\n";
    std::cout << "  LR decay:       " << LR_DECAY << "\n";
    std::cout << "  Momentum:       " << MOMENTUM << "\n";
    std::cout << "  Dropout:        " << DROPOUT_RATE << "\n\n";
    
    // Training loop
    std::cout << "Training...\n";
    std::cout << "------------------------------------------------------------\n";
    
    float lr = INITIAL_LR;
    float best_val_acc = 0.0f;
    
    auto total_start = std::chrono::high_resolution_clock::now();
    
    for (int epoch = 0; epoch < NUM_EPOCHS; epoch++) {
        auto epoch_start = std::chrono::high_resolution_clock::now();
        
        // Train
        int train_samples;
        float train_loss;
        float train_acc = trainEpoch(net, train_loader, lr, train_samples, train_loss);
        train_loss /= train_samples;
        
        // Validate
        float val_acc = evaluate(net, val_loader);
        
        auto epoch_end = std::chrono::high_resolution_clock::now();
        float epoch_time = std::chrono::duration<float>(epoch_end - epoch_start).count();
        float samples_per_sec = train_samples / epoch_time;
        
        // Update best accuracy
        if (val_acc > best_val_acc) {
            best_val_acc = val_acc;
            // Save best model
            // net.save(model_path);
        }
        
        // Print epoch summary
        std::cout << "Epoch " << std::setw(2) << (epoch + 1) << "/" << NUM_EPOCHS
                  << " | loss: " << std::fixed << std::setprecision(4) << train_loss
                  << " | train_acc: " << std::setprecision(2) << (train_acc * 100) << "%"
                  << " | val_acc: " << std::setprecision(2) << (val_acc * 100) << "%"
                  << " | " << std::setprecision(1) << samples_per_sec << " samples/s"
                  << " | lr: " << std::setprecision(5) << lr
                  << "\n";
        
        // Learning rate decay
        lr *= LR_DECAY;
    }
    
    auto total_end = std::chrono::high_resolution_clock::now();
    float total_time = std::chrono::duration<float>(total_end - total_start).count();
    
    std::cout << "------------------------------------------------------------\n\n";
    
    // Final evaluation on test set
    std::cout << "Loading test set...\n";
    DataLoader test_loader(test_path, BATCH_SIZE, false);
    std::cout << "  Test:  " << test_loader.numSamples() << " samples\n\n";
    
    std::cout << "Evaluating on test set...\n";
    float test_acc = evaluate(net, test_loader);
    
    // Summary
    std::cout << "\n============================================================\n";
    std::cout << "                      Training Complete!                     \n";
    std::cout << "============================================================\n";
    std::cout << "  Total training time: " << std::fixed << std::setprecision(1) 
              << total_time << " seconds\n";
    std::cout << "  Best validation accuracy: " << std::setprecision(2) 
              << (best_val_acc * 100) << "%\n";
    std::cout << "  Test accuracy: " << (test_acc * 100) << "%\n";
    std::cout << "============================================================\n\n";
    
    // Print class names
    std::cout << "Classes: ";
    for (int i = 0; i < NUM_CLASSES; i++) {
        std::cout << CATEGORY_NAMES[i];
        if (i < NUM_CLASSES - 1) std::cout << ", ";
    }
    std::cout << "\n\n";
    
    return 0;
}
