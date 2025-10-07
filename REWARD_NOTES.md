# Reward Notes

The core reward shaping lives in `godot/scripts/rl_env.gd`. Each episode awards:

- **Seeker shaping**
  - Distance closure scaled by `distance_reward_scale` (currently `0.35`).
  - Per-step time penalty `seeker_time_penalty` (`-0.08`) to encourage faster tags.
  - Close-proximity bonus that scales linearly inside `seeker_close_radius` (2.5 m) up to `seeker_close_bonus` (`8.0`).
  - `jump_near_bonus` (`1.0`) when the seeker jumps within 3m of the target for dynamic play.
  - `win_bonus` (`25`) when a tag occurs (applied via `_on_tag_event`).
  - Negative `win_bonus` if the timer expires (seeker failure).

- **Hider shaping**
  - Distance expansion scaled by `distance_reward_scale` (sign inverted).
  - Per-step survival bonus `runner_survival_bonus` (now `0.0`).
  - `high_ground_bonus` (`0.02`) when the hider remains above 1.5m to promote vertical evasion.
  - Additional close-proximity penalty mirroring the seeker bonus so the hider loses reward when caught inside 2.5 m.
  - Positive `win_bonus` when the time limit is reached without being tagged.

## Open Items

- Tune bonus magnitudes once seeker/hider policies are trained separately (see `trainer/TODO.md`).
- Consider extra shaping for maintaining line-of-sight or strategic use of obstacles once the arena layout stabilises.
- Logging: ensure `AI_LOG_TRAJECTORIES=1` is used during tuning so reward side-effects can be replayed via `Replay.tscn`.

## Change Log

- 2025-10-07: Aggressively increased seeker proximity incentive (`8` inside 2.5 m) and removed runner survival ticks to prioritize successful tags. — auto-builder
- 2025-10-07: Boosted seeker close-range incentive (`4.0` inside 3 m) and trimmed hider survival bonuses to drive reliable tags. — auto-builder
- 2025-10-07: Increased seeker incentives (time penalty, close-range bonus, larger win reward) and reduced hider stalling bonus to boost tagging success. — auto-builder
- 2025-10-03: Documented shaping parameters prior to policy split work. — auto-builder
