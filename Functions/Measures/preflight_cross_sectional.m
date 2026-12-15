function decision = preflight_cross_sectional(dataset,settings)

    decision = preflight_decision(true,"","");

    if (~all(isfield(dataset,{'Capitalizations','Liabilities'})))
        decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset","Cross Sectional requires capitalizations and liabilities.");
        return;
    end

    [t,n] = size(dataset.Returns);
    lb = dataset.Liabilities;
    lbr = forward_roll_data(lb,dataset.Dates,settings.LiabilityRollMonths);

    if (isfield(dataset,'SeparateAccounts'))
        sa = dataset.SeparateAccounts;
        lb = lb - ((1 - settings.SeparateAccountsFraction) .* sa);
        sar = forward_roll_data(sa,dataset.Dates,settings.LiabilityRollMonths);
        lbr = lbr - ((1 - settings.SeparateAccountsFraction) .* sar);
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;
    sv = [];

    if (isfield(dataset,'StateVariables'))
        sv = dataset.StateVariables;
    end

    dcc_parameters = settings.DCCQ + settings.DCCP;
    dcc_offset = max(settings.DCCQ,settings.DCCP);
    gjr_parameters = (2 * settings.ARCHQ) + settings.GARCHP;
    gjr_offset = max(settings.ARCHQ,settings.GARCHP);
    minimum_length = max([5 size(sv,2) + 3 dcc_offset + dcc_parameters + 1 max(gjr_offset + gjr_parameters + 2)]);

    for i = 1:n
        len = lengths(i);

        if (len < minimum_length)
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset",sprintf('Firm %d has insufficient pre-default observations.',i));
            return;
        end

        indices = (1:len).';
        lb_i = lb(indices,i);
        lbr_i = lbr(indices,i);
        cp_i = dataset.Capitalizations(indices,i);
        r_i = [dataset.IndexReturns(indices) dataset.Returns(indices,i)];

        if (any(~isfinite([lb_i lbr_i]),'all'))
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset",sprintf('Firm %d requires finite pre-default target and rolled liabilities.',i));
            return;
        end

        if (any(cp_i(1:end-1) == 0) || any(lb_i(1:end-1) == 0))
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset",sprintf('Firm %d has zero lagged capitalization or target liabilities, preventing SES calculation.',i));
            return;
        end

        if (rank(r_i - mean(r_i,1)) < 2)
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset",sprintf('Firm %d requires nonconstant, linearly independent market and firm returns.',i));
            return;
        end

        rf = r_i(:,2) - mean(r_i(:,2));

        if (isempty(sv))
            x = [ones(len,1) rf];
        else
            x = [ones(len-1,1) rf(2:end) sv(1:len-1,:)];
        end

        scale = max(abs(x),[],1);

        if (any(~isfinite(scale) | scale == 0) || rank(x ./ scale) < size(x,2))
            decision = preflight_decision(false,"SystemicRisk:InvalidCrossSectionalDataset",sprintf('Firm %d requires a finite, full-rank CoVaR regression design.',i));
            return;
        end
    end

end
