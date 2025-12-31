#include "cuda_crawl/data/dataloader.cuh"
#include "cuda_crawl/kernels.cuh"
#include <fstream>
#include <algorithm>
#include <stdexcept>
#include <cstdio>

namespace cuda_crawl {

DataLoader::DataLoader(const std::string& data_path, int batch_size, bool shuffle)
    : d_images_(nullptr)
    , d_labels_(nullptr)
    , image_size_(784)  // 28x28
    , batch_size_(batch_size)
    , current_idx_(0)
    , shuffle_(shuffle)
    , rng_(42)
{
    loadData(data_path);
    allocateDeviceMemory();
    
    // Initialize indices
    indices_.resize(num_samples_);
    for (int i = 0; i < num_samples_; i++) {
        indices_[i] = i;
    }
    
    if (shuffle_) {
        std::shuffle(indices_.begin(), indices_.end(), rng_);
    }
}

DataLoader::~DataLoader() {
    if (d_images_ != nullptr) {
        cudaFree(d_images_);
    }
    if (d_labels_ != nullptr) {
        cudaFree(d_labels_);
    }
}

// Move constructor
DataLoader::DataLoader(DataLoader&& other) noexcept
    : images_(std::move(other.images_))
    , labels_(std::move(other.labels_))
    , indices_(std::move(other.indices_))
    , d_images_(other.d_images_)
    , d_labels_(other.d_labels_)
    , num_samples_(other.num_samples_)
    , image_size_(other.image_size_)
    , batch_size_(other.batch_size_)
    , current_idx_(other.current_idx_)
    , shuffle_(other.shuffle_)
    , rng_(std::move(other.rng_))
{
    other.d_images_ = nullptr;
    other.d_labels_ = nullptr;
}

// Move assignment
DataLoader& DataLoader::operator=(DataLoader&& other) noexcept {
    if (this != &other) {
        // Free existing device memory
        if (d_images_ != nullptr) {
            cudaFree(d_images_);
        }
        if (d_labels_ != nullptr) {
            cudaFree(d_labels_);
        }

        // Move data
        images_ = std::move(other.images_);
        labels_ = std::move(other.labels_);
        indices_ = std::move(other.indices_);
        d_images_ = other.d_images_;
        d_labels_ = other.d_labels_;
        num_samples_ = other.num_samples_;
        image_size_ = other.image_size_;
        batch_size_ = other.batch_size_;
        current_idx_ = other.current_idx_;
        shuffle_ = other.shuffle_;
        rng_ = std::move(other.rng_);

        other.d_images_ = nullptr;
        other.d_labels_ = nullptr;
    }
    return *this;
}

void DataLoader::reset() {
    current_idx_ = 0;
    
    if (shuffle_) {
        std::shuffle(indices_.begin(), indices_.end(), rng_);
    }
}

bool DataLoader::hasNext() const {
    return current_idx_ < num_samples_;
}

Batch DataLoader::nextBatch() {
    if (!hasNext()) {
        throw std::runtime_error("No more batches available");
    }
    
    // Compute actual batch size (may be smaller for last batch)
    int remaining = num_samples_ - current_idx_;
    int actual_batch_size = std::min(batch_size_, remaining);
    
    // Copy batch to device
    copyBatchToDevice(current_idx_, actual_batch_size);
    
    // Advance index
    current_idx_ += actual_batch_size;
    
    return Batch{d_images_, d_labels_, actual_batch_size};
}

void DataLoader::loadData(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open data file: " + path);
    }
    
    // Read header
    char magic[4];
    file.read(magic, 4);
    if (magic[0] != 'D' || magic[1] != 'R' || magic[2] != 'A' || magic[3] != 'W') {
        throw std::runtime_error("Invalid data file format (bad magic)");
    }
    
    uint32_t version, num_samples, image_size;
    file.read(reinterpret_cast<char*>(&version), 4);
    file.read(reinterpret_cast<char*>(&num_samples), 4);
    file.read(reinterpret_cast<char*>(&image_size), 4);
    
    if (version != 1) {
        throw std::runtime_error("Unsupported data file version");
    }
    
    if (image_size != 784) {
        throw std::runtime_error("Unexpected image size");
    }
    
    num_samples_ = static_cast<int>(num_samples);
    image_size_ = static_cast<int>(image_size);
    
    // Read data
    images_.resize(num_samples_ * image_size_);
    labels_.resize(num_samples_);
    
    std::vector<uint8_t> buffer(1 + image_size_);  // 1 byte label + 784 bytes image
    
    for (int i = 0; i < num_samples_; i++) {
        file.read(reinterpret_cast<char*>(buffer.data()), 1 + image_size_);
        
        // Label
        labels_[i] = static_cast<int>(buffer[0]);
        
        // Image (normalize to [0, 1])
        for (int j = 0; j < image_size_; j++) {
            images_[i * image_size_ + j] = static_cast<float>(buffer[1 + j]) / 255.0f;
        }
    }
    
    file.close();
    
    printf("Loaded %d samples from %s\n", num_samples_, path.c_str());
}

void DataLoader::allocateDeviceMemory() {
    // Allocate for max batch size
    CUDA_CHECK(cudaMalloc(&d_images_, batch_size_ * image_size_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels_, batch_size_ * sizeof(int)));
}

void DataLoader::copyBatchToDevice(int start_idx, int batch_size) {
    // Gather batch using shuffled indices
    std::vector<float> batch_images(batch_size * image_size_);
    std::vector<int> batch_labels(batch_size);
    
    for (int i = 0; i < batch_size; i++) {
        int idx = indices_[start_idx + i];
        
        // Copy image
        for (int j = 0; j < image_size_; j++) {
            batch_images[i * image_size_ + j] = images_[idx * image_size_ + j];
        }
        
        // Copy label
        batch_labels[i] = labels_[idx];
    }
    
    // Transfer to device
    CUDA_CHECK(cudaMemcpy(d_images_, batch_images.data(),
                          batch_size * image_size_ * sizeof(float),
                          cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemcpy(d_labels_, batch_labels.data(),
                          batch_size * sizeof(int),
                          cudaMemcpyHostToDevice));
}

// =============================================================================
// Synthetic Data Loader (for testing)
// =============================================================================

// Helper class for synthetic data
class SyntheticDataLoader : public DataLoader {
public:
    SyntheticDataLoader(int num_samples, int num_classes, int batch_size, 
                        unsigned int seed);
};

DataLoader createSyntheticDataLoader(int num_samples, int num_classes,
                                      int batch_size, unsigned int seed) {
    // Create a temporary binary file with synthetic data
    std::string temp_path = "synthetic_data_temp.bin";
    
    std::ofstream file(temp_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot create synthetic data file");
    }
    
    // Write header
    file.write("DRAW", 4);
    uint32_t version = 1;
    uint32_t n_samples = static_cast<uint32_t>(num_samples);
    uint32_t img_size = 784;
    file.write(reinterpret_cast<char*>(&version), 4);
    file.write(reinterpret_cast<char*>(&n_samples), 4);
    file.write(reinterpret_cast<char*>(&img_size), 4);
    
    // Generate synthetic data
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> label_dist(0, num_classes - 1);
    std::uniform_int_distribution<int> pixel_dist(0, 255);
    
    std::vector<uint8_t> buffer(1 + 784);
    
    for (int i = 0; i < num_samples; i++) {
        // Random label
        buffer[0] = static_cast<uint8_t>(label_dist(rng));
        
        // Random pixels (with some structure based on label)
        int label = buffer[0];
        for (int j = 0; j < 784; j++) {
            // Add some pattern based on label
            int row = j / 28;
            int col = j % 28;
            int base = ((row + col + label * 3) % 10) * 25;
            buffer[1 + j] = static_cast<uint8_t>(
                std::min(255, std::max(0, base + pixel_dist(rng) % 50))
            );
        }
        
        file.write(reinterpret_cast<char*>(buffer.data()), 1 + 784);
    }
    
    file.close();
    
    // Create loader and delete temp file
    DataLoader loader(temp_path, batch_size, true);
    std::remove(temp_path.c_str());
    
    return loader;
}

}  // namespace cuda_crawl
