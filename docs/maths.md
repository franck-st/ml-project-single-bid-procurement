# Maths notes

The gradients I use, written down so I can check the code against them.

## Ridge

Objective, with n examples and the intercept b not penalised:

    J(w, b) = (1 / 2n) (||Xw + b - y||² + alpha ||w||²)

    r      = Xw + b - y
    dJ/dw  = (X^T r + alpha w) / n
    dJ/db  = mean(r)

The step is 1 / L, where L is the largest eigenvalue of X^T X / n (plus 1 for the intercept column).
I get it by power iteration: v <- X^T X v, then normalise.
With Nesterov momentum the gradient is taken at z = w + i/(i+3) (w - w_old).

## Softmax

K classes, W has one column per class.

    P = softmax(XW + b)          (subtract the max of each row first, or exp overflows)
    J = - (1/n) sum_i log P[i, y_i] + (alpha/2) ||W||²

    dJ/dW = X^T (P - Y) / n + alpha W
    dJ/db = mean(P - Y)

Y is the one-hot matrix of the true classes. The tests compare dJ/dW with finite differences.

## SVM, one against all

Y[i, k] = +1 if example i is in class k, -1 otherwise.

    J = (1/n) sum_i sum_k max(0, 1 - Y[i,k] (x_i . w_k + b_k)) + (alpha/2) ||W||²

The hinge has no derivative at margin 1, so it is a sub-gradient:

    for every (i, k) with margin < 1 :  -Y[i,k] x_i   goes into column k

## Perceptron

No gradient as such. When the prediction is wrong, add x to the weights of the right class and
remove it from the predicted one. I keep the average of the weights over all the steps.
