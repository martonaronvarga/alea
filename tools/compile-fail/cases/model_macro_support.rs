use alkat::distributions::modeling::ModelBuilderExt;
fn main() {
    let _model = alkat::model! { |b| parameters { mu: real(), sigma: real() } {
        b.normal_observations("data", &[1.,2.], mu, &sigma)?;
    }};
}
