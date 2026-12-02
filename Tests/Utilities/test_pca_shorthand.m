function tests = test_pca_shorthand()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,"Core","Utilities")));

end

function test_unscaled_pca(test_case)

    data = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    [coefficients,scores,explained] = pca_shorthand(data,false);

    verifyEqual(test_case,explained,[84; 16],AbsTol=1e-10);
    verifyEqual(test_case,coefficients.' * coefficients,eye(2),AbsTol=1e-12);
    verifyEqual(test_case,scores * coefficients.',data - mean(data,1),AbsTol=1e-12);

end

function test_standardized_pca(test_case)

    data = [-3 1; -2 -1; -1 -1; 1 -1; 2 -1; 3 1];
    [coefficients,scores,explained] = pca_shorthand(data,true);

    % Equal eigenvalues leave the individual eigenvectors undetermined.
    verifyEqual(test_case,explained,[50; 50],AbsTol=1e-10);
    verifyEqual(test_case,coefficients.' * coefficients,eye(2),AbsTol=1e-12);
    verifyEqual(test_case,scores * coefficients.',(data - mean(data,1)) ./ std(data,0,1),AbsTol=1e-12);

end
