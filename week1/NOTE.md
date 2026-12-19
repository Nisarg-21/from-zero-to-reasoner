# Week 1 note

I ran REINFORCE on CartPole with and without a learned baseline V(s), on seeds 0, 1 and 2, using the starter settings (500 episodes, gamma 0.99, lr 0.01). V(s) is a small network trained on the returns with MSE loss, and the advantage is G_t - V(s_t).

## Did the baseline help?

Yes. It learned faster and ended up more reliable.

| | avg length (all episodes) | avg length (last 100) |
|---|---|---|
| without baseline (seed 0 / 1 / 2) | 180 / 161 / 175 | 405 / 245 / 9 |
| with baseline (seed 0 / 1 / 2) | 324 / 347 / 191 | 473 / 469 / 434 |

With the baseline, two seeds hit 500 steps by around episode 120. Without it, no seed got there before episode 190. At the end, all three baseline runs were above 430, while the vanilla runs were all over the place, and seed 2 completely collapsed to about 9 steps. The seeds also disagreed a bit less with the baseline. Both versions still had some big drops after reaching 500, and three seeds is not a lot, so I wouldn't read too much into the exact numbers.

## Why should it help?

The policy gradient is the average of grad log pi(a|s) times the return G. Subtracting a baseline b(s) doesn't change this average, because

E[grad log pi(a|s) * b(s)] = b(s) * grad (sum over a of pi(a|s)) = b(s) * grad(1) = 0.

So the baseline adds no bias. What it does change is the noise. In CartPole every reward is +1, so every return is positive, and plain REINFORCE pushes up every action it took, just some more than others. With G - V(s), an action only gets pushed up if it did better than expected from that state, and pushed down if it did worse. The numbers being multiplied are smaller and centred around zero, so the gradient estimate has lower variance, and the same learning rate gives steadier progress. Choosing b(s) close to V(s) is roughly the best choice for cutting that variance.

The vanilla code already subtracts the mean return of each episode, which is a rough version of the same idea, but it's one number per episode. V(s) gives a different baseline for each state, which is why it works better.
