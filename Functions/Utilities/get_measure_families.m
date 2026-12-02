% Returns the fixed dispatch entries for migrated measure families.
%
% [OUTPUT]
% families = A row structure array of family names, identifiers and function handles.
%
% [NOTES]
% Entries are ordered by execution order; handles are never persisted.

function families = get_measure_families()

    families = struct('Name',{'Component','Connectedness','Spillover','TailDependence','CrossQuantilogram','RegimeSwitching','BubblesDetection','Liquidity','CrossSectional','CrossEntropy','Default'}, ...
        'Identifier',{"component","connectedness","spillover","tail_dependence","cross_quantilogram","regime_switching","bubbles_detection","liquidity","cross_sectional","cross_entropy","default"}, ...
        'Run',{@run_component,@run_connectedness,@run_spillover,@run_tail_dependence,@run_cross_quantilogram,@run_regime_switching,@run_bubbles_detection,@run_liquidity,@run_cross_sectional,@run_cross_entropy,@run_default}, ...
        'Validate',{@validate_component_result,@validate_connectedness_result,@validate_spillover_result,@validate_tail_dependence_result,@validate_cross_quantilogram_result,@validate_regime_switching_result,@validate_bubbles_detection_result,@validate_liquidity_result,@validate_cross_sectional_result,@validate_cross_entropy_result,@validate_default_result}, ...
        'Analyze',{@analyze_component_result,@analyze_connectedness_result,@analyze_spillover_result,@analyze_tail_dependence_result,@analyze_cross_quantilogram_result,@analyze_regime_switching_result,@analyze_bubbles_detection_result,@analyze_liquidity_result,@analyze_cross_sectional_result,@analyze_cross_entropy_result,@analyze_default_result});

end
