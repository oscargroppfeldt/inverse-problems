// Nonnegative weighted Laplace prior, i.e. independent exponential priors,
// in column-scaled coordinates x = s .* c (A has unit-norm columns).
//   S | x ~ N(A x, sigma^2 I),   x_i ~ Exp(rate_i),   rate_i = (w_i / s_i) / gamma.
// Equivalent to (2.13): w^T c / gamma = (w ./ s)^T x / gamma. The constraint
// lower=0 makes Stan sample log x and add the Jacobian log x automatically.
data {
  int<lower=1> m;
  int<lower=1> n;
  matrix[m, n] A;              // column-normalized forward operator
  vector[m] S;                 // observed absorption coefficients (cm^-1)
  real<lower=0> sigma;         // noise standard deviation (cm^-1)
  vector<lower=0>[n] rate;     // prior rates of x
}
parameters {
  vector<lower=0>[n] x;
}
model {
  x ~ exponential(rate);
  S ~ normal_id_glm(A, 0, x, sigma);    // efficient N(S | A x, sigma^2 I)
}
