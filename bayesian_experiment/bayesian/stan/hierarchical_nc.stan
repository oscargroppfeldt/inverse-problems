// Nonnegative hierarchical prior, non-centred form, scaled coordinates.
//   x_i | theta_i ~ HN(0, theta_i),  theta_i ~ InvGamma(beta, vartheta_i),
// written as x_i = sqrt(theta_i) z_i with z_i ~ HN(0, 1), so that z and theta
// are independent a priori and the funnel of Remark 4.15 is not in the prior.
// The half-normal is the standard normal restricted to z >= 0; the factor 2
// is a constant and is omitted. vartheta is in scaled units (s_i^2 vartheta_c,i).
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
  vector<lower=0>[n] z;
  vector<lower=0>[n] theta;
}
transformed parameters {
  vector[n] x = sqrt(theta) .* z;
}
model {
  theta ~ inv_gamma(beta, vartheta);
  z ~ std_normal();
  S ~ normal_id_glm(A, 0, x, sigma);
}
