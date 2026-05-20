function minisuperspace_clifford_factorization()
% Toy MATLAB analogue of the factorized minisuperspace model.
a = linspace(0.4, 5.0, 200)';
k = 1.2;
W = k * a;
Wp = k * ones(size(a));
Uplus = W.^2 + Wp;
Uminus = W.^2 - Wp;
figure;
plot(a, W, 'LineWidth', 2);
xlabel('Scale factor a'); ylabel('W(a)'); title('Minisuperspace Superpotential');
figure;
plot(a, Uplus, 'LineWidth', 2); hold on;
plot(a, Uminus, 'LineWidth', 2);
xlabel('Scale factor a'); ylabel('Potential'); title('Partner Potentials'); legend('U_+', 'U_-');
end
