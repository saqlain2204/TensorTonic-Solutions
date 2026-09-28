# Evaluate a Scalar Neuron

A scalar neuron combines several inputs into one number, adds a bias, and passes the result through an activation function. This problem separates those two stages so both the preactivation and the final tanh output remain visible.

---

## The weighted sum

Each input has one aligned weight. Multiplying an input by its weight gives that input's contribution to the neuron. Summing all contributions and adding the scalar bias produces the preactivation:

$$
a = \sum_{i=1}^{n} w_i x_i + b
$$

The weight controls both direction and scale. A positive weight preserves the input's sign, a negative weight reverses it, and a larger magnitude gives that input more influence on the sum. The bias shifts the total independently of the inputs.

---

## The tanh output

The preactivation can be any finite scalar. Tanh compresses it into the interval from $-1$ to $1$:

$$
y = \tanh(a)
$$

Keeping $a$ separate from $y$ makes the neuron's behavior easier to interpret. The weighted sum shows the raw evidence collected from the inputs, while the activation shows the bounded value passed to the next computation.

---

## Elementwise multiplication followed by reduction

The input and weight tensors are one-dimensional and aligned. Their elementwise product forms all weighted contributions:

$$
(x_1w_1,\ x_2w_2,\ldots,\ x_nw_n)
$$

Summing that tensor reduces it to one scalar. Adding the scalar bias keeps the result scalar, and applying tanh produces another scalar. No matrix multiplication is required for a single neuron represented this way.

---

## A complete example

Consider two inputs. The first input is $2$ with weight $-3$, while the second input is $0$ with weight $1$. Let the bias be approximately $6.881374$.

The two weighted contributions are:

$$
2(-3)=-6
$$

$$
0(1)=0
$$

Adding them with the bias gives:

$$
a = -6 + 0 + 6.881374 \approx 0.881374
$$

The final output is:

$$
y = \tanh(0.881374) \approx 0.707107
$$

The return value contains both scalar tensors, first the preactivation and then the activated output.

---

## What happens with no inputs

Empty aligned input and weight tensors produce no weighted contributions. Their sum is zero, so the bias becomes the entire preactivation:

$$
a = 0 + b = b
$$

For a bias of $0.75$, the neuron returns a preactivation of $0.75$ and a tanh output of approximately $0.635149$. Supporting this case follows naturally when the implementation uses a tensor sum rather than assuming at least one element exists.

---

## Dtype and device preservation

The inputs, weights, and bias share a floating dtype and device. Performing the multiplication, sum, addition, and tanh directly with PyTorch tensors preserves both properties in the returned scalars.

Converting intermediate values into Python numbers is unnecessary and can discard device information or alter dtype behavior. The complete forward path should remain in tensor operations.

---

## Implementation order

* Multiply aligned inputs and weights element by element.
* Sum all weighted contributions into a scalar tensor.
* Add the scalar bias to obtain the preactivation.
* Apply tanh to obtain the neuron output.
* Return the preactivation first and the output second.

---

## Pitfalls

* **Adding the bias to every contribution.** The scalar bias is added once after the weighted contributions are summed.
* **Returning only the activation.** The contract requires both the preactivation and tanh output.
* **Assuming nonempty vectors.** Empty aligned vectors are valid and leave the bias as the preactivation.
* **Leaving tensor operations.** Python scalar conversions can break dtype or device preservation.
* **Misaligning inputs and weights.** Each weight belongs to the input at the same position.

A scalar neuron is a short pipeline with two distinct meanings: the weighted sum gathers evidence, and tanh transforms that evidence into a bounded output.

---