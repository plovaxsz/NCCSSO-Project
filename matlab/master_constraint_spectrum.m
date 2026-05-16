function master_constraint_spectrum()
% Toy MATLAB analogue of the Master Constraint spectrum.
rng(1234);
C1 = diag([0 0 1 2 3 4]);
C2 = diag([0 0 2 1 3 4]);
M = C1' * C1 + C2' * C2;
figure;
plot(eig(M), 'o-');
xlabel('Index'); ylabel('Eigenvalue'); title('Master Constraint Spectrum');
end
