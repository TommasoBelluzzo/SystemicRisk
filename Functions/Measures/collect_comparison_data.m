% Collects comparison indicators from completed canonical family results.
%
% [INPUT]
% results = Completed measure family results from one execution.
% dataset = The corresponding canonical dataset.
%
% [OUTPUT]
% data = The unsmoothed, observation-aligned indicator matrix.
% labels = Indicator labels in comparison order.
% families = The corresponding family identifier for each indicator.

function [data,labels,families] = collect_comparison_data(results,dataset)

    arguments
        results
        dataset
    end

    t = numel(dataset.Dates);
    data = zeros(t,0);
    labels = strings(1,0);
    families = strings(1,0);
    registry = get_measure_families();
    execution_serial = [];
    execution_date = [];

    for i = 1:numel(registry)
        family = registry(i);

        if (~isfield(results,family.Name))
            continue;
        end

        result = results.(family.Name);

        if (~isequal(result.Family,family.Identifier))
            error('SystemicRisk:InvalidComparisonData','Unexpected family identity for %s.',family.Identifier);
        end

        if (isempty(execution_serial))
            execution_serial = result.ExecutionSerial;
            execution_date = result.ExecutionDate;
        elseif (~isequal(result.ExecutionSerial,execution_serial) || ~isequal(result.ExecutionDate,execution_date))
            error('SystemicRisk:InvalidComparisonData','Comparison results must belong to the same execution.');
        end

        switch family.Identifier
            case "component"
                values = [result.AbsorptionRatio result.CATFIN result.CorrelationSurprise result.TurbulenceIndex];
                names = ["CO-AR","CO-CATFIN","CO-CS","CO-TI"];
            case "connectedness"
                if (isfield(dataset,'Groups'))
                    values = [result.DCI result.ConnectionsInOut result.ConnectionsInOutOther];
                    names = ["CN-DCI","CN-CIO","CN-CIOO"];
                else
                    values = [result.DCI result.ConnectionsInOut];
                    names = ["CN-DCI","CN-CIO"];
                end
            case "spillover"
                values = result.SpilloverIndex;
                names = "SP-SI";
            case "tail_dependence"
                values = [result.AverageChi result.AsymptoticDependenceRate result.FinancialRiskMeter];
                names = ["TD-ACHI","TD-ADR","TD-FRM"];
            case "cross_quantilogram"
                values = result.CQI;
                names = "CQ-CQI";

                if (isfield(result,'PCQI'))
                    values = [values result.PCQI];
                    names = [names "CQ-PCQI"];
                end
            case "regime_switching"
                values = [result.AverageProbabilities result.JointProbabilities];
                names = ["RS" + string(result.StateCounts(:).') + "-AP", ...
                    "RS" + string(result.StateCounts(:).') + "-JP"];
            case "bubbles_detection"
                values = [result.MBSADF result.ABSADF result.DBSADF];
                names = ["BD-MBSADF","BD-ABSADF","BD-DBSADF"];
            case "liquidity"
                if (isfield(result,'AverageILLIQC'))
                    values = [result.AverageHHLR result.AverageILLIQ result.AverageILLIQC ...
                        result.AverageRIS result.AverageTR result.AverageVR];
                    names = ["LI-HHLR","LI-ILLIQ","LI-ILLIQC","LI-RIS","LI-TR","LI-VR"];
                else
                    values = [result.AverageHHLR result.AverageILLIQ ...
                        result.AverageRIS result.AverageTR result.AverageVR];
                    names = ["LI-HHLR","LI-ILLIQ","LI-RIS","LI-TR","LI-VR"];
                end
            case "cross_sectional"
                values = [result.AverageCAViaR result.AverageCoVaR result.AverageDeltaCoVaR ...
                    result.AverageMES result.AverageSES result.AverageSRISK];
                names = ["CS-CAViaR","CS-CoVaR","CS-DCoVaR","CS-MES","CS-SES","CS-SRISK"];
            case "cross_entropy"
                values = [result.JPoD result.FSI result.PCE];
                names = ["CE-JPoD","CE-FSI","CE-PCE"];
            case "default"
                values = [result.AverageD2D result.AverageD2C result.PortfolioD2D ...
                    result.PortfolioD2C result.DIP result.SCCAJES];
                names = ["DE-AD2D","DE-AD2C","DE-PD2D","DE-PD2C","DE-DIP","DE-SCCAJES"];
            otherwise
                error('SystemicRisk:InvalidComparisonFamily','No comparison mapping exists for %s.',family.Identifier);
        end

        if (~isa(values,'double') || ~isreal(values) || ~isequal(size(values),[t numel(names)]))
            error('SystemicRisk:InvalidComparisonData','The comparison indicators of %s are not aligned with the dataset.',family.Identifier);
        end

        data = [data values]; %#ok<AGROW>
        labels = [labels names]; %#ok<AGROW>
        families = [families repmat(family.Identifier,1,numel(names))]; %#ok<AGROW>
    end

end
