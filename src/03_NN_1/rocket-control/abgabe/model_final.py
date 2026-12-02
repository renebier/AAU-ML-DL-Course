"""
A basic neural network for the rocket control practical.
Change 1: Standardized normalization with parameters from the training set, Activation Functions, and Lag Inputs.
Change 2: Width and depth of the network increased to improve performance.
Change 3: Huber Loss Function with a scalar to emphasize thrust over gimbal angles and to be more robust to outliers.
Change 4: Separate engine on/off output (trained with BCE in the notebook), so thrust can be exactly 0,
          plus an "engine is off" flag as an extra input.
Change 5: Use ADAMW optimizer with weight decay to improve generalization and reduce overfitting and pick best epoch based on validation loss.
Change 6: Seconds until touchdown added as an extra input (current + lags), to help the model know when to start slowing down.
Change 7: Tilt at touchdown added as an extra input (current + lags): theta + omega * seconds until touchdown,
          the tilt the rocket will have when it lands if it keeps rotating at its current speed.
          Landings fail above 4 degrees of tilt, so this helps the model know when to start correcting the angle.
Change 8 (removed): Thrust force vector as an extra input (the sideways and upward part of the engine's push,
          from actual_thrust and the direction theta + actual_gimbal). On 200 unseen test flights it lowered
          landing success from 49.5% to 30%, so the code was taken out again.
Change 9: Sideways air push added as an extra input (current + lags), built from the airspeed vx - wind_x:
          air resistance grows with airspeed squared and air density, so crosswind pushes the rocket off the pad.
          USE_EXTRA switches each group of extra inputs on or off, to compare the model with and without it.
          Result (5 trainings each, 200 unseen test flights): together with Change 10 it raised the mean score
          from 28.5 to 37.7 and safe landings from 31% to 42%; with the old "last 2 s count 3x" weighting it made
          no difference (31.0 with and without).
Change 10: Smooth emphasis on the later stages of the landing in the training loss (train.ipynb): a row counts
          1 + 4 * exp(-seconds before touchdown / 2 s) times, so 5x at touchdown, instead of "last 2 s count 3x".
          Result (5 trainings each, 200 unseen test flights): mean score 31.0 -> 37.7, safe landings 34% -> 42%.
          ENGINE_ON_CUTOFF is searched again after every training, on separate tuning flights.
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

ROCKET_CENTER_Y = 18.0  # y position of the rocket's center of mass when it is on the ground, in meters.
# Lag inputs: besides the current observation, the model also gets the observations from
# 1, 2 and 3 control steps earlier in the same flight (one control step = 0.1 s).
# Set LAGS = () to train the same model without lags, for example to compare the two.
LAGS = (1, 2, 3)
# Seconds between two observations, in the data and in the simulator.
CONTROL_STEP = 0.1
# In the simulator the throttle is also an on/off switch: exactly 0 = engine off (0 N), and any
# throttle above 0, even 0.00001, = engine on with at least the minimum thrust (482,000 N).
# The expert uses 0.00001 for "engine on at minimum thrust", so that is the smallest "on" value.
MIN_THROTTLE = 1e-5
# Engine-on score above this -> engine on. 0.0 means "on if the model thinks on is more than 50% likely".
# Lower values switch the engine on earlier when the model is unsure, e.g. -1.0 is about 27%, -2.0 about 12%.
# The best value depends on the trained weights, so train.ipynb searches it after every training
# ("Engine cutoff") and its export cell refuses to save weights if this value does not match.
# For the submitted weights: good from -3.5 to -1.25, a sharp drop from -1.0 on; -2.0 is in the middle.
ENGINE_ON_CUTOFF = -2.0

# Names of all model inputs, in the order the model expects them: the 12 current features,
# then the 12 features one step earlier ("x_lag1", "y_lag1", ...), then two steps earlier, and so on.
INPUTS = FEATURES + [f"{name}_lag{lag}" for lag in LAGS for name in FEATURES]

# Extra inputs the model computes itself in forward() from INPUTS, so they also work in the
# sandbox, which only sends the 12 raw measurements:
#   "engine_off": 1 if the engine is off right now (actual_thrust is 0), else 0.
#   "seconds_to_touchdown": height above touchdown (y - ROCKET_CENTER_Y) / descent speed,
#       i.e. how many seconds until the rocket reaches the ground if it keeps its current vertical speed.
#   "tilt_at_touchdown": theta + omega * seconds_to_touchdown, i.e. how far from upright (in radians)
#       the rocket will be when it lands if it keeps rotating at its current speed. The landing score
#       fails above 4 degrees of tilt, so this shows when the model has to start correcting the angle.
#   "air_push_x": the sideways push of the air on the rocket in newtons. It comes from the airspeed,
#       the rocket's velocity minus the wind (vx - wind_x, vy - wind_y), and grows with airspeed squared
#       and air density, like the drag in rocket_physics.forces. (vx - wind_x alone would add nothing:
#       it is a plain subtraction, which the first Linear layer can already compute from vx and wind_x.)
#   These inputs are computed for the current observation and for every lag,
#   so the model also sees how they changed over the last control steps.
TOUCHDOWN_INPUTS = ["seconds_to_touchdown"] + [
    f"seconds_to_touchdown_lag{lag}" for lag in LAGS
]
TILT_INPUTS = ["tilt_at_touchdown"] + [f"tilt_at_touchdown_lag{lag}" for lag in LAGS]
AIR_PUSH_INPUTS = ["air_push_x"] + [f"air_push_x_lag{lag}" for lag in LAGS]
EXTRA_GROUPS = {
    "engine_off": ["engine_off"],
    "seconds_to_touchdown": TOUCHDOWN_INPUTS,
    "tilt_at_touchdown": TILT_INPUTS,
    "air_push_x": AIR_PUSH_INPUTS,
}
# Which groups of extra inputs the model uses. Remove a name to train the model without that group,
# for example to compare with and without one feature. Weights only fit the list they were trained with.
USE_EXTRA = [
    "engine_off",
    "seconds_to_touchdown",
    "tilt_at_touchdown",
    "air_push_x",
]
EXTRA_INPUTS = [name for group in USE_EXTRA for name in EXTRA_GROUPS[group]]
# Reference area of the rocket in m^2 (rocket_calibration.py), used for the air push.
ROCKET_AREA = 10.5209
# Descending slower than this (hovering or rising) counts as this speed, so we never divide by 0.
MIN_DESCENT_SPEED = 0.5  # m/s
# Upper limit for seconds_to_touchdown: hovering or rising would give huge values (99% of the data is below 16 s).
MAX_SECONDS_TO_TOUCHDOWN = 30.0
# Limit for tilt_at_touchdown: 45 degrees. Far from touchdown omega * seconds can get very large;
# beyond 45 degrees the exact value does not matter any more (only 2% of the data is beyond it).
MAX_TILT_AT_TOUCHDOWN = 0.785398  # radians = 45 degrees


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
            # the last layer should have len(TARGETS) output features.
            # The layers between should have input and output features that match
            # For example, the 32 out and 32 in match in this example.
            # Add more layers by just adding more nn.(some function) lines in the nn.Sequential container.
            self.layers = nn.Sequential(
                # Input normalisation with a fixed mean and std from the training data (replaces BatchNorm).
                # Call model.set_normalisation(train_x) once before training.
                # + the EXTRA_INPUTS that add_features computes
                # (engine flag, seconds to touchdown, tilt at touchdown, sideways air push).
                FixedNormalisation(len(INPUTS) + len(EXTRA_INPUTS)),
                # Linear is in the form (number_of_input_features, number_of_output_features)
                nn.Linear(len(INPUTS) + len(EXTRA_INPUTS), 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                # 3 outputs: thrust level, gimbal, and the engine-on score (> 0 means "engine on").
                nn.Linear(32, len(TARGETS) + 1),
            )

            # Memory of the last observations seen in flight, used to build the lag inputs.
            self.reset()
            # The engine-on score of the last forward() call. The notebook trains it with BCE.
            self.engine_logit = None

        def engine_off_flag(self, observation):
            """One column: 1 if the engine is off right now (actual_thrust is 0), else 0."""
            engine_off = observation[..., FEATURES.index("actual_thrust")] == 0.0
            return engine_off.float().unsqueeze(-1)

        def columns(self, name):
            """Column numbers of one measurement: now, 1 step earlier, 2 steps earlier, ..."""
            return [INPUTS.index(name)] + [
                INPUTS.index(f"{name}_lag{lag}") for lag in LAGS
            ]

        def seconds_to_touchdown(self, observation):
            """Seconds until touchdown for the current observation and every lag (TOUCHDOWN_INPUTS)."""
            # Indexing with a list of columns makes a new tensor, so the input itself is not changed.
            height = (observation[..., self.columns("y")] - ROCKET_CENTER_Y).clamp_min(
                0.0
            )
            # vy is negative while falling, so the descent speed is -vy.
            descent_speed = (-observation[..., self.columns("vy")]).clamp_min(
                MIN_DESCENT_SPEED
            )
            return (height / descent_speed).clamp_max(MAX_SECONDS_TO_TOUCHDOWN)

        def tilt_at_touchdown(self, observation, seconds):
            """Tilt when landing at the current rotation speed, for now and every lag (TILT_INPUTS).

            seconds is the output of seconds_to_touchdown, so every time step uses its own seconds.
            """
            theta = observation[..., self.columns("theta")]
            omega = observation[..., self.columns("omega")]
            tilt = theta + omega * seconds
            return tilt.clamp(-MAX_TILT_AT_TOUCHDOWN, MAX_TILT_AT_TOUCHDOWN)

        def air_push_x(self, observation):
            """Sideways push of the air in newtons, for now and every lag (AIR_PUSH_INPUTS).

            The simulator's drag coefficient depends on the angle of attack and is not known here,
            so this is the push for a drag coefficient of 1 (the network learns the real scale).
            """
            # Airspeed = the rocket's velocity relative to the air around it.
            airspeed_x = (
                observation[..., self.columns("vx")]
                - observation[..., self.columns("wind_x")]
            )
            airspeed_y = (
                observation[..., self.columns("vy")]
                - observation[..., self.columns("wind_y")]
            )
            airspeed = torch.sqrt(airspeed_x**2 + airspeed_y**2)
            density = observation[..., self.columns("air_density")]
            # Drag = 0.5 * density * area * airspeed^2, pointing against the airspeed,
            # so its sideways part is -0.5 * density * area * airspeed * airspeed_x.
            return -0.5 * density * ROCKET_AREA * airspeed * airspeed_x

        def add_features(self, observation):
            """Add the EXTRA_INPUTS of every group in USE_EXTRA behind the raw inputs, in that order."""
            seconds = self.seconds_to_touchdown(observation)
            groups = {
                "engine_off": self.engine_off_flag(observation),
                "seconds_to_touchdown": seconds,
                "tilt_at_touchdown": self.tilt_at_touchdown(observation, seconds),
                "air_push_x": self.air_push_x(observation),
            }
            return torch.cat(
                [observation] + [groups[name] for name in USE_EXTRA], dim=-1
            )

        def set_normalisation(self, inputs):
            """Fix the mean and std of the normalisation layer from the training inputs."""
            # The training inputs do not have the extra inputs yet, so add them here too,
            # otherwise the normalisation would have fewer columns than the network gets.
            inputs = self.add_features(inputs)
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

        # Output activations: they keep the commands inside the limits the simulator accepts.
        def gimbal_activation(self, x):
            # Gives values in the range [-1, 1] which is the range of gimbal angles
            # Added a threshold since tanh cant return exactly -1 or 1, which are the gimbal values when the rocket is at full left or right gimbal.
            # x holds a whole batch, so the check is done per value with torch.where
            # (a plain `if` only works for a single number): values beyond ±0.99999 become exactly ±1.
            sat = torch.tanh(x)
            return torch.where(sat.abs() > 0.99999, sat.sign(), sat)

        def thrust_activation(self, level, engine_score):
            # Gives values in the range [0, 1] which is the range of thrust values.
            # Sigmoid can never return exactly 0, but 0 is the only value that switches the engine off.
            # So the on/off decision comes from its own output (engine_score):
            #   engine_score > ENGINE_ON_CUTOFF  -> engine on: sigmoid(level), but at least MIN_THROTTLE
            #   otherwise                        -> engine off: exactly 0
            on_thrust = torch.sigmoid(level).clamp_min(MIN_THROTTLE)
            engine_on = engine_score > ENGINE_ON_CUTOFF
            return torch.where(engine_on, on_thrust, torch.zeros_like(on_thrust))

        def forward(self, observation):
            # In flight (local simulator or online sandbox) the model only gets the 12 current
            # measurements, so it adds the lag columns itself from memory.
            # During training the lag columns are already in the data (see add_lags).

            if LAGS and observation.shape[-1] == len(FEATURES):
                observation = self.lag_inputs_from_history(observation)
            # The extra inputs are computed after the lags are in place, so they exist for every lag
            # both in training and in flight.
            observation = self.add_features(observation)
            x = self.layers(observation)
            # Keep the engine-on score, so the notebook can train the on/off decision with BCE.
            self.engine_logit = x[..., 2]
            # This stacks the outputs of the two activation functions along the last dimension
            # so that the output has shape (batch_size, 2) where the first column is thrust and the second column is gimbal.
            return torch.stack(
                (
                    self.thrust_activation(x[..., 0], engine_score=x[..., 2]),
                    self.gimbal_activation(x[..., 1]),
                ),
                dim=-1,
            )

    return RocketNetwork()
