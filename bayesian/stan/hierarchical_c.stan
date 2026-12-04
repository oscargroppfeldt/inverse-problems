// Nonnegative hierarchical prior, centred form (for comparison and for
// strongly identified states, where the non-centred form has its own funnel).
// HN(0, theta) is N(0, theta) restricted to x >= 0; because the mean is 0 the
// truncation constant is 1/2 for every theta, so no T[0, ] term is needed.
data {
  int<lower=1> m;
  int<lower=1> n;
  matrix[m, n] A;
  vector[m] S;
  real<lower=0> sigma;
  real<lower=0> beta;
  vector<lower=0>[n] vartheta;
}
parameters {
  vector<lower=0>[n] x;
  vector<lower=0>[n] theta;
}
model {
  theta ~ inv_gamma(beta, vartheta);
  x ~ normal(0, sqrt(theta));
  S ~ normal_id_glm(A, 0, x, sigma);
}
