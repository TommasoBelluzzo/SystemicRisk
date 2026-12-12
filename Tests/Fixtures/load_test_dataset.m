% Loads an independent working copy of the shared reference dataset.
%
% [INPUT]
% minimal = Whether to retain only the mandatory fields and first three firms.
%
% [OUTPUT]
% dataset = The raw reference dataset with 252 observations and three or four firms.
%
% [NOTES]
% The fixture is resolved relative to this function and is never modified.
% Load the MAT contents directly so tests of load_dataset remain independent
% of the function under test. Call load_dataset on a temporary copy to test
% the production validation and preprocessing contract.

function dataset = load_test_dataset(minimal)

    validateattributes(minimal,{'logical'},{'scalar'});

    fixture_path = fullfile(fileparts(mfilename('fullpath')),'dataset.mat');
    contents = load(fixture_path,'dataset');
    dataset = contents.dataset;

    if (minimal)
        source = dataset;
        dataset = struct();
        dataset.SchemaVersion = source.SchemaVersion;
        dataset.Dates = source.Dates;
        dataset.FirmNames = source.FirmNames(1:3);
        dataset.Returns = source.Returns(:,1:3);
        dataset.DefaultDates = source.DefaultDates(1:3);
        dataset.IndexName = source.IndexName;
        dataset.IndexReturns = source.IndexReturns;
    end

end
