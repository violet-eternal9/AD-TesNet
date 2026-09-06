"""Training configuration for the 35-class RSI-CB256 dataset."""

img_size = 224
concepts_per_class = 10
prototype_channels = 64
prototype_activation_function = "log"
add_on_layers_type = "regular"

train_batch_size = 32
test_batch_size = 64
train_push_batch_size = 32
num_workers = 4
sampler_power = 0.5

joint_optimizer_lrs = {
    "features": 1e-4,
    "add_on_layers": 3e-3,
    "prototype_vectors": 3e-3,
}
joint_lr_step_size = 10
warm_optimizer_lrs = {
    "add_on_layers": 3e-3,
    "prototype_vectors": 3e-3,
}
last_layer_optimizer_lr = 1e-4
last_layer_iterations = 10

coefs = {
    "crs_ent": 1,
    "clst": 0.8,
    "sep": -0.08,
    "l1": 1e-4,
    "orth": 1e-4,
    "sub_sep": -1e-7,
}

num_train_epochs = 30
num_warm_epochs = 5
push_start = 10
push_epochs = [10, 20, 29]
