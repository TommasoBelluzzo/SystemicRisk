function decision = preflight_regime_switching(dataset,~)

    decision = preflight_decision(true,"","");
    [t,n] = size(dataset.Returns);
    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;

    for i = 1:n
        r = dataset.Returns(1:lengths(i),i);

        if (var(r) <= 0)
            decision = preflight_decision(false,"SystemicRisk:InvalidRegimeSwitchingDataset",sprintf('Firm %d requires a nonconstant pre-default sample.',i));
            return;
        end
    end

end
