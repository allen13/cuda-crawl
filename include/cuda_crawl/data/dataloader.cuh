#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <random>

namespace cuda_crawl {

/**
 * @brief Batch of data for training/inference
 */
struct Batch {
    float* images;   // Device pointer [batch_size, 784]
    int* labels;     // Device pointer [batch_size]
    int size;        // Actual batch size (may be smaller for last batch)
};

/**
 * @brief Data loader for Quick, Draw! dataset
 * 
 * Loads binary data files and provides batched iteration.
 */
class DataLoader {
public:
    /**
     * @brief Construct data loader
     * 
     * @param data_path Path to binary data file
     * @param batch_size Batch size
     * @param shuffle Whether to shuffle data each epoch
     */
    DataLoader(const std::string& data_path, int batch_size, bool shuffle = true);
    
    ~DataLoader();
    
    // Disable copy
    DataLoader(const DataLoader&) = delete;
    DataLoader& operator=(const DataLoader&) = delete;
    // Enable move
    DataLoader(DataLoader&& other) noexcept;
    DataLoader& operator=(DataLoader&& other) noexcept;
    
    /**
     * @brief Reset to beginning and optionally shuffle
     */
    void reset();
    
    /**
     * @brief Check if there are more batches
     */
    bool hasNext() const;
    
    /**
     * @brief Get next batch
     * 
     * @return Batch with device pointers
     */
    Batch nextBatch();
    
    /**
     * @brief Get total number of samples
     */
    int numSamples() const { return num_samples_; }
    
    /**
     * @brief Get number of batches per epoch
     */
    int numBatches() const { 
        return (num_samples_ + batch_size_ - 1) / batch_size_; 
    }
    
    /**
     * @brief Get batch size
     */
    int batchSize() const { return batch_size_; }
    
    /**
     * @brief Get image size (784 for 28x28)
     */
    int imageSize() const { return image_size_; }
    
    /**
     * @brief Get number of classes
     */
    int numClasses() const { return 10; }
    
private:
    /**
     * @brief Load data from binary file
     */
    void loadData(const std::string& path);
    
    /**
     * @brief Allocate device memory
     */
    void allocateDeviceMemory();
    
    /**
     * @brief Copy batch to device
     */
    void copyBatchToDevice(int start_idx, int batch_size);
    
    // Host data
    std::vector<float> images_;      // [num_samples, 784] normalized
    std::vector<int> labels_;        // [num_samples]
    std::vector<int> indices_;       // Shuffled indices
    
    // Device data (pre-allocated for max batch)
    float* d_images_;
    int* d_labels_;
    
    // Configuration
    int num_samples_;
    int image_size_;
    int batch_size_;
    int current_idx_;
    bool shuffle_;
    
    // Random number generator
    std::mt19937 rng_;
};

/**
 * @brief Create synthetic data for testing (no file needed)
 * 
 * @param num_samples Number of samples to generate
 * @param num_classes Number of classes
 * @param batch_size Batch size
 * @param seed Random seed
 * @return DataLoader with synthetic data
 */
DataLoader createSyntheticDataLoader(int num_samples, int num_classes,
                                      int batch_size, unsigned int seed = 42);

}  // namespace cuda_crawl
