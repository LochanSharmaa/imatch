# Cluster Sizing and Training Notes

Actual training requirements depend on image size, model depth, optimizer state, number of identities, storage speed, network speed, and augmentation load.

## Recommended baseline

- Multi-GPU Linux training environment
- Fast local NVMe cache or distributed object storage with high throughput
- PyTorch distributed training
- AMP mixed precision
- Periodic checkpointing
- Separate evaluation workers

## Bottlenecks to watch

- Image decode throughput
- Metadata CSV parsing at very large scale
- Classifier head memory when the number of identities is very high
- Label noise and duplicate identities
- Slow validation if all pairs are evaluated each cycle

## Improvements after baseline

- Replace CSV with Parquet/WebDataset shards
- Add partial-FC or sampled softmax for huge identity count
- Add hard-negative mining between epochs
- Train ensemble backbones only after single-model baseline is stable
- Add ONNX/TensorRT export only after benchmark validation

