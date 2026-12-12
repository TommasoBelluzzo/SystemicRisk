% [INPUT]
% data = A float t-by-n matrix (-Inf,Inf) representing the model input.
% normalize = A boolean that indicates whether to normalize the model input (optional, default=true).
%
% [OUTPUT]
% coefficients = A float n-by-n matrix (-Inf,Inf) representing the PCA coefficients.
% scores = A float t-by-n matrix (-Inf,Inf) representing the PCA scores.
% explained = A column vector of floats [0,100] of length n representing the percentage of total variance explained by each PCA component.

function [coefficients,scores,explained] = pca_shorthand(data,normalize)

    arguments
        data
        normalize = true
    end

    data(:,any(isnan(data),1)) = [];

    if (normalize)
        m = mean(data,1,'omitnan');

        s = std(data,0,1,'omitnan');
        s(s == 0) = 1;

        data = (data - m) ./ s;
    end

    [coefficients,scores,~,~,explained] = pca(data,'Economy',false);

end