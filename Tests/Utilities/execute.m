function [results,directory] = execute(test_case,configuration)

    root = test_case.TestData.Root;
    [results,directory] = execute_measures(configuration,test_case.TestData.Dataset,root,fullfile(root,'configuration.json'));
    contents = load(fullfile(directory,'execution.mat'),'execution');
    execution = contents.execution;
    families = get_measure_families();
    enabled = arrayfun(@(family)configuration.Measures.(family.Name).Enabled,families);
    expected = reshape(sort([families(enabled).Identifier]),1,[]);

    if (nnz(expected ~= "cross_quantilogram") >= 2)
        expected(end+1) = "comparison";
    end

    analysis = configuration.Analysis;
    analyzed = reshape(expected(ismember(expected,analysis.Measures)),1,[]);

    if (analysis.Comparison && ismember("comparison",expected))
        analyzed(end+1) = "comparison";
    end

    assertEmpty(test_case,execution.Errors);
    assertEmpty(test_case,execution.SkippedFamilies);
    assertEqual(test_case,execution.Status,"completed");
    assertEqual(test_case,execution.ExpectedFamilies,expected);
    assertEqual(test_case,execution.CompletedFamilies,expected);
    verifyEqual(test_case,execution.DatasetAnalysisRequested,analysis.Dataset);
    verifyEqual(test_case,execution.DatasetAnalyzed,analysis.Dataset);
    verifyEqual(test_case,execution.ComparisonAnalysisRequested,analysis.Comparison);
    verifyEqual(test_case,execution.ExpectedAnalysisFamilies,analyzed);
    verifyEqual(test_case,execution.AnalyzedFamilies,analyzed);
    expected_plots = analyzed;

    if (analysis.Dataset)
        expected_plots = ["dataset" expected_plots];
    end

    verifyEqual(test_case,reshape(string([execution.PlotCounts.Family]),1,[]),expected_plots);
    verifyTrue(test_case,all([execution.PlotCounts.Saved] > 0));
    verifyTrue(test_case,all([execution.PlotCounts.Failed] == 0));

end
