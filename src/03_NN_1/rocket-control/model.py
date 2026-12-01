"""
A basic neural network for the rocket control practical.
Change 1: Standardized normalization with parameters from the training set, Activation Functions, and Lag Inputs.
Change 2: Width and depth of the network increased to improve performance. (With this setup it overfits on lr=0.002, epochs>28)
"""

FEATURES = [
    "x",
    "y",
    "vx",
    "vy",
    "theta",
    "omega",
    "fuel_mass",
    "actual_thrust",
    "actual_gimbal",
    "wind_x",
    "wind_y",
    "air_density",
]
TARGETS = ["thrust", "gimbal"]

# Lag inputs: besides the current observation, the model also gets the observations from
# 1, 2 and 3 control steps earlier in the same flight (one control step = 0.1 s).
# Set LAGS = () to train the same model without lags, for example to compare the two.
LAGS = (1, 2, 3)
# Seconds between two observations, in the data and in the simulator.
CONTROL_STEP = 0.1

# Names of all model inputs, in the order the model expects them: the 12 current features,
# then the 12 features one step earlier ("x_lag1", "y_lag1", ...), then two steps earlier, and so on.
INPUTS = FEATURES + [f"{name}_lag{lag}" for lag in LAGS for name in FEATURES]


def add_lags(frame):
    """Return the dataframe sorted by flight and time, with the lag columns from INPUTS added.

    Lags are taken within each flight (run_id) only, so a row never sees another flight's data.
    The first rows of a flight have no earlier observations yet, so the flight's first
    observation is used for those lags. The model does exactly the same in flight
    (see lag_inputs_from_history), so training and flying give the model the same kind of inputs.

    Only the notebook uses this for training; the sandbox never calls it.
    """
    import pandas as pd

    lag_columns = [name for name in INPUTS if name not in FEATURES]
    # Drop old lag columns first, so running a notebook cell twice does not add them twice.
    frame = frame.drop(columns=lag_columns, errors="ignore").sort_values(
        ["run_id", "step"]
    )
    flights = frame.groupby("run_id")[FEATURES]
    first_observation = flights.transform("first")
    lagged = [
        flights.shift(lag).fillna(first_observation).add_suffix(f"_lag{lag}")
        for lag in LAGS
    ]
    return pd.concat([frame, *lagged], axis=1)


# The sandbox calls this so don't change the name or signature.
def create_model():
    """Return a small PyTorch network that accepts raw observations."""
    # PyTorch is required when training or evaluating the model.
    import torch
    from torch import nn
    # You may also want to use the following
    # from torch.nn import functional as F

    # Some useful PyTorch functions:
    # nn.Sequential: a container for a sequence of layers
    # nn.BatchNorm1d: normalize features using batch statistics and a learned scale and offset
    # nn.Linear: a fully connected layer: Wx + b
    # nn.ReLU: a ReLU activation function
    # nn.Tanh: a tanh activation function
    # nn.Sigmoid: a sigmoid activation function
    # nn.Module: the base class for all PyTorch models

    # For use in the forward pass or in the activation functions, you can use the following:
    # torch.stack: stack tensors along a new dimension
    # torch.relu: apply the ReLU function elementwise
    # torch.tanh: apply the tanh function elementwise
    # torch.sigmoid: apply the sigmoid function elementwise

    class FixedNormalisation(nn.Module):
        """A layer that turns every input column into (value - mean) / std.

        It does the same job as nn.BatchNorm1d, but BatchNorm uses the mean and std of each batch
        while training. This layer uses one fixed mean and std per column, computed once from the
        whole training set with set_from(train_x), so it behaves the same in training and in flight.
        """

        # Type hints for the buffers created in __init__, so the editor knows they are tensors.
        mean: torch.Tensor
        std: torch.Tensor

        def __init__(self, num_features):
            super().__init__()
            # register_buffer keeps these numbers inside the model: they are saved in
            # weights.safetensors together with the weights, but the optimiser never changes them.
            self.register_buffer("mean", torch.zeros(num_features))
            self.register_buffer("std", torch.ones(num_features))

        def set_from(self, inputs):
            """Store the mean and standard deviation of every column of the training inputs."""
            self.mean.copy_(inputs.mean(dim=0))
            # clamp_min avoids dividing by zero for a column that never changes.
            self.std.copy_(inputs.std(dim=0).clamp_min(1e-6))

        def forward(self, x):
            return (x - self.mean) / self.std

    class RocketNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            # You can add more layers in the nn.Sequential container below.
            # The first layer should have len(INPUTS) input features and
            # the last layer should have 3 output features (engine on/off, throttle level, gimbal).
            # The layers between should have input and output features that match
            # For example, the 32 out and 32 in match in this example.
            # Add more layers by just adding more nn.(some function) lines in the nn.Sequential container.
            self.layers = nn.Sequential(
                # Input normalisation with a fixed mean and std from the training data (replaces BatchNorm).
                # Call model.set_normalisation(train_x) once before training.
                FixedNormalisation(len(INPUTS)),
                # Linear is in the form (number_of_input_features, number_of_output_features)
                nn.Linear(len(INPUTS), 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                # Three raw outputs: engine on/off score, throttle level, gimbal (see raw_outputs).
                nn.Linear(32, len(TARGETS) + 1),
            )

            # Memory of the last observations seen in flight, used to build the lag inputs.
            self.reset()

        def set_normalisation(self, inputs):
            """Fix the mean and std of the normalisation layer from the training inputs."""
            for layer in self.layers:
                if isinstance(layer, FixedNormalisation):
                    layer.set_from(inputs)

        def reset(self):
            """Forget the remembered observations. Call this before a new flight starts."""
            self.history = None

        def lag_inputs_from_history(self, observation):
            """Add the lag columns in flight, where only the 12 current measurements are given.

            The model remembers the observations from its previous calls, newest first:
            self.history has shape (flights in the batch, max(LAGS), 12).
            """
            # The current observation repeated: what the history looks like when a flight starts.
            fresh = observation.unsqueeze(1).repeat(1, max(LAGS), 1)
            if (
                self.history is None
                or self.history.shape[0] != observation.shape[0]
                or self.history.device != observation.device
            ):
                # Nothing usable to remember: either this is the first call, or the number of flights
                # in the batch changed (a flight finished), so the rows no longer match the remembered
                # flights. Start as if every flight had just begun, like the first rows in training.
                history = fresh
            else:
                # Find rows where a new flight has started without reset() being called.
                # Within one flight the new position must be close to
                # previous position + CONTROL_STEP * previous velocity (in the data never more than 0.1 m off),
                # and fuel can only go down. A jump of more than 1 m, or more fuel, means a new flight.
                previous = self.history[:, 0]
                x, y, vx, vy, fuel = (
                    FEATURES.index(name) for name in ("x", "y", "vx", "vy", "fuel_mass")
                )
                jump_x = (
                    observation[:, x] - previous[:, x] - CONTROL_STEP * previous[:, vx]
                ).abs()
                jump_y = (
                    observation[:, y] - previous[:, y] - CONTROL_STEP * previous[:, vy]
                ).abs()
                new_flight = (
                    (jump_x > 1.0)
                    | (jump_y > 1.0)
                    | (observation[:, fuel] > previous[:, fuel])
                )
                history = torch.where(new_flight[:, None, None], fresh, self.history)

            lagged = [history[:, lag - 1] for lag in LAGS]
            # Remember the current observation as the newest one and drop the oldest.
            self.history = torch.cat(
                (observation.unsqueeze(1), history[:, :-1]), dim=1
            ).detach()
            return torch.cat((observation, *lagged), dim=-1)

        # Update these to use a torch activation function instead of just returning x
        def gimbal_activation(self, x):
            # Gives values in the range [-1, 1] which is the range of gimbal angles
            return torch.tanh(x)

        def thrust_activation(self, x):
            # Gives values in the range [0, 1]: the throttle level while the engine is on
            return torch.sigmoid(x)

        def raw_outputs(self, observation):
            """Return the three raw outputs: engine on/off score, throttle level and gimbal.

            Why three outputs and not two: in the simulator a throttle of exactly 0 switches the
            engine off, but ANY throttle above 0 (even 0.00001) runs it at 482,000 N or more
            (rocket_physics.py). Sigmoid never reaches exactly 0, so with one thrust output the
            engine could never be switched off. So the network makes a separate on/off decision:
            - engine_on_score: above 0 means "engine on" (a raw score, no activation;
              the training loss turns it into a probability with binary cross-entropy)
            - throttle_level: how much thrust while the engine is on, in [0, 1]
            - gimbal: in [-1, 1]
            The notebook's loss uses these directly; forward() turns them into the final commands.
            """
            # In flight (local simulator or online sandbox) the model only gets the 12 current
            # measurements, so it adds the lag columns itself from memory.
            # During training the lag columns are already in the data (see add_lags).
            if LAGS and observation.shape[-1] == len(FEATURES):
                observation = self.lag_inputs_from_history(observation)
            x = self.layers(observation)
            engine_on_score = x[..., 0]
            throttle_level = self.thrust_activation(x[..., 1])
            gimbal = self.gimbal_activation(x[..., 2])
            return engine_on_score, throttle_level, gimbal

        def forward(self, observation):
            engine_on_score, throttle_level, gimbal = self.raw_outputs(observation)
            # Engine on: use the throttle level. Engine off: throttle exactly 0.
            thrust = torch.where(engine_on_score > 0, throttle_level, torch.zeros_like(throttle_level))
            # The output has shape (batch_size, 2): the first column is thrust and the second column is gimbal.
            return torch.stack((thrust, gimbal), dim=-1)

    return RocketNetwork()
