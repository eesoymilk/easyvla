"""Octo finetuning entrypoint — runs INSIDE the Docker container.

Based on models/octo/examples/02_finetune_new_observation_action.py
Adapted for the vicon_robot dataset (language-conditioned, joint-position actions).

Usage (inside container):
    python /octo/scripts/octo_finetune.py \
        --pretrained_path=hf://rail-berkeley/octo-small-1.5 \
        --data_dir=/data/vicon_robot \
        --dataset_name=vicon_robot \
        --save_dir=/experiments \
        --batch_size=128 \
        --num_steps=5000
"""
from absl import app, flags, logging
import flax
import jax
import optax
import tensorflow as tf
import tqdm
import wandb

from octo.data.dataset import make_single_dataset
from octo.model.components.action_heads import L1ActionHead
from octo.model.components.tokenizers import LowdimObsTokenizer
from octo.model.octo_model import OctoModel
from octo.utils.jax_utils import initialize_compilation_cache
from octo.utils.spec import ModuleSpec
from octo.utils.train_utils import (
    freeze_weights,
    merge_params,
    process_text,
    TrainState,
)

FLAGS = flags.FLAGS

flags.DEFINE_string("pretrained_path", None, "Path to pre-trained Octo checkpoint.")
flags.DEFINE_string("data_dir", None, "Path to RLDS dataset directory.")
flags.DEFINE_string("dataset_name", "vicon_robot", "RLDS dataset name.")
flags.DEFINE_string("save_dir", "/experiments", "Directory for saving checkpoints.")
flags.DEFINE_integer("batch_size", 128, "Batch size.")
flags.DEFINE_integer("num_steps", 5000, "Number of training steps.")
flags.DEFINE_bool("freeze_transformer", False, "Freeze pre-trained transformer weights.")

# Action / observation dimensions for vicon_robot
ACTION_DIM = 7   # joint_positions (6) + gripper (1)
PROPRIO_DIM = 14  # ee_pose (7) + gripper (1) + joint_positions (6)
ACTION_HORIZON = 4  # Octo default chunking


def main(_):
    assert (
        FLAGS.batch_size % jax.device_count() == 0
    ), f"Batch size {FLAGS.batch_size} must be divisible by device count {jax.device_count()}."

    initialize_compilation_cache()
    tf.config.set_visible_devices([], "GPU")

    wandb.init(name=f"finetune_{FLAGS.dataset_name}", project="easyvla")

    # --- Load pretrained model ---
    logging.info("Loading pre-trained model from %s ...", FLAGS.pretrained_path)
    pretrained_model = OctoModel.load_pretrained(FLAGS.pretrained_path)

    # --- Load dataset ---
    logging.info("Loading dataset %s from %s ...", FLAGS.dataset_name, FLAGS.data_dir)
    dataset = make_single_dataset(
        dataset_kwargs=dict(
            name=FLAGS.dataset_name,
            data_dir=FLAGS.data_dir,
            image_obs_keys={"primary": "image"},
            proprio_obs_key="proprio",
            language_key="language_instruction",
            standardize_fn=ModuleSpec.create(
                "vicon_robot_transform:vicon_robot_dataset_transform"
            ),
            action_normalization_mask=[True] * 6 + [False],  # don't normalize gripper
        ),
        traj_transform_kwargs=dict(
            window_size=1,
            action_horizon=ACTION_HORIZON,
        ),
        frame_transform_kwargs=dict(
            resize_size={"primary": (256, 256)},
        ),
        train=True,
    )

    train_data_iter = (
        dataset.repeat()
        .unbatch()
        .shuffle(10000)
        .batch(FLAGS.batch_size)
        .iterator()
    )

    # Process text and prepare batches
    text_processor = pretrained_model.text_processor

    def process_batch(batch):
        batch = process_text(batch, text_processor)
        del batch["dataset_name"]
        return batch

    train_data_iter = map(process_batch, train_data_iter)
    example_batch = next(train_data_iter)

    # --- Modify model config for vicon_robot ---
    config = pretrained_model.config

    # Remove wrist camera tokenizer (we only have one camera)
    if "wrist" in config["model"]["observation_tokenizers"]:
        del config["model"]["observation_tokenizers"]["wrist"]

    # Add proprio tokenizer for 14D state
    config["model"]["observation_tokenizers"]["proprio"] = ModuleSpec.create(
        LowdimObsTokenizer,
        n_bins=256,
        bin_type="normal",
        low=-2.0,
        high=2.0,
        obs_keys=["proprio"],
    )

    # Replace action head for 7D joint_positions + gripper
    config["model"]["heads"]["action"] = ModuleSpec.create(
        L1ActionHead,
        action_horizon=ACTION_HORIZON,
        action_dim=ACTION_DIM,
        readout_key="readout_action",
    )

    # --- Initialize model and merge weights ---
    logging.info("Initializing model for new observation/action space...")
    model = OctoModel.from_config(
        config,
        example_batch,
        text_processor,
        verbose=True,
        dataset_statistics=dataset.dataset_statistics,
    )
    merged_params = merge_params(model.params, pretrained_model.params)
    model = model.replace(params=merged_params)
    del pretrained_model

    # --- Optimizer ---
    learning_rate = optax.join_schedules(
        [optax.linear_schedule(0, 3e-5, 100), optax.constant_schedule(3e-5)], [100]
    )
    tx = optax.adamw(learning_rate)
    frozen_keys = model.config["optimizer"]["frozen_keys"]
    if FLAGS.freeze_transformer:
        frozen_keys.append("BlockTransformer_0")
    tx = freeze_weights(tx, model.params, frozen_keys)
    train_state = TrainState.create(
        rng=jax.random.PRNGKey(1234),
        model=model,
        tx=tx,
    )

    # --- Loss and train step ---
    def loss_fn(params, batch, rng, train=True):
        bound_module = model.module.bind({"params": params}, rngs={"dropout": rng})
        transformer_embeddings = bound_module.octo_transformer(
            batch["observation"],
            batch["task"],
            batch["observation"]["timestep_pad_mask"],
            train=train,
        )
        action_loss, action_metrics = bound_module.heads["action"].loss(
            transformer_embeddings,
            batch["action"],
            batch["observation"]["timestep_pad_mask"],
            batch["action_pad_mask"],
            train=train,
        )
        return action_loss, action_metrics

    @jax.jit
    def train_step(state, batch):
        rng, dropout_rng = jax.random.split(state.rng)
        (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state.model.params, batch, dropout_rng, train=True
        )
        new_state = state.apply_gradients(grads=grads, rng=rng)
        return new_state, info

    # --- Training loop ---
    logging.info("Starting finetuning for %d steps ...", FLAGS.num_steps)
    for i in tqdm.tqdm(range(FLAGS.num_steps), total=FLAGS.num_steps, dynamic_ncols=True):
        batch = next(train_data_iter)
        train_state, update_info = train_step(train_state, batch)

        if (i + 1) % 100 == 0:
            update_info = jax.device_get(update_info)
            wandb.log(
                flax.traverse_util.flatten_dict({"training": update_info}, sep="/"),
                step=i,
            )

        if (i + 1) % 1000 == 0:
            logging.info("Saving checkpoint at step %d ...", i)
            train_state.model.save_pretrained(
                step=i, checkpoint_path=FLAGS.save_dir
            )

    # Final save
    train_state.model.save_pretrained(
        step=FLAGS.num_steps - 1, checkpoint_path=FLAGS.save_dir
    )
    logging.info("Finetuning complete. Checkpoints saved to %s", FLAGS.save_dir)


if __name__ == "__main__":
    app.run(main)
