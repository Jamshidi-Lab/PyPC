def calc_scale_factor(
        obj_dft,
        dict_idx_dft,
        obj_ptb,
        dict_idx_ptb,
        axis=1
        ):
        
    ag10_dft_mean_kappa = obj_dft.df_kappa.loc[dict_idx_dft['vs'],dict_idx_dft['es']].abs().mean(axis=axis).values
    ag10_ptb_mean_kappa = obj_ptb.df_kappa.loc[dict_idx_ptb['vs'],dict_idx_ptb['es']].abs().mean(axis=axis).values
    abs_values = ag10_dft_mean_kappa / ag10_ptb_mean_kappa
    mean_abs_values = abs_values.mean()
    std_abs_values = abs_values.std()
    
    if axis == 0:
        print("Mode: Average on Electronic States")
    elif axis == 1:
        print("Mode: Average on Vibrational States")
    print("Mean of Kappa Absolute Values:", mean_abs_values)
    print("Standard Deviation of Kappa Absolute Values:", std_abs_values)
    print("\n")