% Loads an independent working copy of the shared reference dataset.
%
% [OUTPUT]
% dataset = The reference dataset with 252 observations and four firms.
%
% [NOTES]
% The fixture is resolved relative to this function and is never modified.
% Load the MAT contents directly so tests of load_dataset remain independent
% of the function under test. Call load_dataset on a temporary copy to test
% the production validation and preprocessing contract.

function dataset = load_test_dataset()

    fixture_path = fullfile(fileparts(mfilename('fullpath')),'dataset.mat');
    contents = load(fixture_path,'dataset');
    dataset = contents.dataset;

end