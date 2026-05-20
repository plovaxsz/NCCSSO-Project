function graph_refinement_model()
% Toy MATLAB analogue of graph refinement.
G1 = graph([1 2], [2 3]);
G2 = graph([1 2 3], [2 3 4]);
subplot(1,2,1); plot(G1); title('Level 1');
subplot(1,2,2); plot(G2); title('Level 2');
end
